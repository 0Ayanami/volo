# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a RoboTwin 2.0 task with an OpenPI WebSocket policy or a simulator smoke test."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime
import importlib
import json
import logging
import os
from pathlib import Path
import re
import sys

import numpy as np


LOGGER = logging.getLogger(__name__)
CAMERA_KEYS = {
    "head_camera": "observation/image",
    "left_camera": "observation/wrist_image_left",
    "right_camera": "observation/wrist_image_right",
}


def _read_yaml(path: Path) -> dict:
    import yaml

    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def load_task_config(root: Path, task_name: str, config_name: str) -> dict:
    """Resolve RoboTwin's task, camera, and embodiment configuration."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", task_name):
        raise ValueError(f"Invalid RoboTwin task name: {task_name!r}")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", config_name):
        raise ValueError(f"Invalid RoboTwin configuration name: {config_name!r}")
    if not (root / "envs" / f"{task_name}.py").is_file():
        raise FileNotFoundError(f"RoboTwin task {task_name!r} was not found in {root / 'envs'}")

    config_dir = root / "env_cfg" / "task_config"
    if not config_dir.is_dir():
        config_dir = root / "task_config"
    config = _read_yaml(config_dir / f"{config_name}.yml")
    embodiment = config.get("embodiment")
    if not isinstance(embodiment, list) or len(embodiment) not in (1, 3):
        raise ValueError("RoboTwin embodiment must be [dual_arm] or [left, right, spacing]")

    types = _read_yaml(config_dir / "_embodiment_config.yml")
    left = embodiment[0]
    right = embodiment[1] if len(embodiment) == 3 else left
    for side, name in (("left", left), ("right", right)):
        robot_file = str(types[name]["file_path"])
        config[f"{side}_robot_file"] = robot_file
        config[f"{side}_embodiment_config"] = _read_yaml(root / robot_file / "config.yml")

    camera = config["camera"]
    head = _read_yaml(config_dir / "_camera_config.yml")[camera["head_camera_type"]]
    camera.update(collect_head_camera=True, collect_wrist_camera=True)
    config["data_type"].update(rgb=True, qpos=True)
    config.update(
        task_name=task_name,
        task_config=config_name,
        dual_arm_embodied=len(embodiment) == 1,
        head_camera_h=head["h"],
        head_camera_w=head["w"],
        eval_mode=True,
        render_freq=0,
        save_data=False,
        eval_video_log=False,
        eval_video_save_dir=None,
    )
    if len(embodiment) == 3:
        config["embodiment_dis"] = embodiment[2]
    return config


def build_wire_observation(
    observation: dict, *, instruction: str, task_name: str, episode_id: str, step: int
) -> dict:
    """Keep native RGB views and the complete left-then-right qpos vector."""
    try:
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    except KeyError as exc:
        raise ValueError("RoboTwin observation is missing joint_action.vector") from exc
    if state.ndim != 1 or state.size == 0 or not np.all(np.isfinite(state)):
        raise ValueError("RoboTwin joint_action.vector must be a nonempty finite vector")
    wire = {
        "observation/state": state,
        "prompt": instruction,
        "__episode_id": episode_id,
        "__step": step,
        "__task_slug": task_name,
    }
    for camera, key in CAMERA_KEYS.items():
        try:
            image = np.asarray(observation["observation"][camera]["rgb"])
        except KeyError as exc:
            raise ValueError(f"RoboTwin observation is missing {camera}.rgb") from exc
        if image.ndim != 3 or image.shape[-1] != 3 or image.size == 0 or image.dtype != np.uint8:
            raise ValueError(f"RoboTwin {camera} must be an HWC uint8 RGB image")
        wire[key] = np.ascontiguousarray(image)
    return wire


def validate_actions(actions, action_dim: int) -> np.ndarray:
    """Accept one absolute target or an action chunk in the simulator's qpos order."""
    chunk = np.asarray(actions, dtype=np.float32)
    if chunk.ndim == 1:
        chunk = chunk[None, :]
    if chunk.ndim != 2 or len(chunk) == 0 or chunk.shape[1] != action_dim:
        raise ValueError(f"Expected qpos actions with shape (N, {action_dim}), got {chunk.shape}")
    if not np.all(np.isfinite(chunk)):
        raise ValueError("RoboTwin qpos actions must be finite")
    return chunk


@contextmanager
def _connect_policy(host: str, port: int):
    from websockets.sync.client import connect

    from vlm_orchestrator.utils.codec import packb, unpackb

    with connect(f"ws://{host}:{port}", compression=None, max_size=None) as socket:
        def recv():
            frame = socket.recv(timeout=120)
            if isinstance(frame, str):
                raise RuntimeError(f"RoboTwin policy returned a WebSocket error: {frame}")
            return unpackb(frame)

        recv()  # OpenPI sends a metadata frame on connect.

        def infer(observation):
            socket.send(packb(observation))
            return recv()

        yield infer


def run_episode(
    env, *, args, config: dict, seed: int, episode_id: str, infer: Callable | None
) -> dict:
    """Run one episode, or render the initial cameras and apply one hold action."""
    setup = deepcopy(config)
    setup["save_path"] = str(args.output_dir)
    episode_index = seed - args.seed
    instruction = args.instruction or args.task.replace("_", " ")
    try:
        env.setup_demo(now_ep_num=episode_index, seed=seed, is_test=True, **setup)
        env.set_instruction(instruction)
        horizon = min(env.step_lim, args.max_steps or env.step_lim)
        step = 0
        state = None
        while step < horizon and not env.eval_success:
            wire = build_wire_observation(
                env.get_obs(), instruction=instruction, task_name=args.task,
                episode_id=episode_id, step=step,
            )
            state = wire["observation/state"]
            if infer is None:
                from PIL import Image

                for camera, key in CAMERA_KEYS.items():
                    Image.fromarray(wire[key]).save(args.output_dir / f"{episode_id}_{camera}.png")
                actions = state[None, :]
            else:
                actions = infer(wire)["actions"]
            chunk = validate_actions(actions, state.size)
            for target in chunk[:min(args.replan_steps, horizon - step)]:
                env.take_action(target, action_type="qpos")
                step += 1
                if env.eval_success:
                    break
            if infer is None:
                break
        result = {
            "episode_id": episode_id,
            "seed": seed,
            "steps": step,
            "success": bool(env.eval_success),
            "action_dim": None if state is None else state.size,
        }
    except BaseException:
        try:
            env.close_env()
        except Exception:
            LOGGER.exception("RoboTwin cleanup failed after an episode error")
        raise
    else:
        clear_cache_freq = config.get("clear_cache_freq", 0)
        if clear_cache_freq and (episode_index + 1) % clear_cache_freq == 0:
            env.close_env(clear_cache=True)
        else:
            env.close_env()
        return result


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", default=os.environ.get("ROBOTWIN_ROOT"),
                        help="RoboTwin 2.0 checkout directory (or ROBOTWIN_ROOT)")
    parser.add_argument("--task", default="beat_block_hammer")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--instruction", help="Natural-language policy instruction")
    parser.add_argument("--seed", type=int, default=0, help="First simulator seed")
    parser.add_argument("--num-episodes", type=_positive_int, default=1)
    parser.add_argument("--max-steps", type=_positive_int, help="Cap RoboTwin's task horizon")
    parser.add_argument("--replan-steps", type=_positive_int, default=5)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=_positive_int, default=8019)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/robotwin") / datetime.now().strftime("eval-%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--smoke", action="store_true",
                        help="Render an observation and take one hold action without a policy")
    args = parser.parse_args()
    if not args.robotwin_root:
        parser.error("set --robotwin-root or ROBOTWIN_ROOT")
    if not args.smoke and not (args.instruction or "").strip():
        parser.error("--instruction is required for policy evaluation")
    if not 0 <= args.seed <= 2**32 - args.num_episodes:
        parser.error("the requested episode seeds must be in the range [0, 2**32)")

    logging.basicConfig(level=logging.INFO)
    root = Path(args.robotwin_root).expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    config = load_task_config(root, args.task, args.task_config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "task": args.task,
        "task_config": args.task_config,
        "robotwin_root": str(root),
        "instruction": args.instruction,
        "smoke": args.smoke,
        "episodes": [],
    }

    # RoboTwin task assets still include paths relative to its checkout.
    original_directory = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        task_module = importlib.import_module(f"envs.{args.task}")
        task_class = getattr(task_module, args.task)
        for seed in range(args.seed, args.seed + args.num_episodes):
            policy = nullcontext() if args.smoke else _connect_policy(args.host, args.port)
            with policy as infer:
                result = run_episode(
                    task_class(), args=args, config=config, seed=seed,
                    episode_id=f"{args.task}_{seed}", infer=infer,
                )
            report["episodes"].append(result)
            summary_path = args.output_dir / "summary.json"
            summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            LOGGER.info("Episode result %s", result)
    finally:
        os.chdir(original_directory)
        sys.path.remove(str(root))


if __name__ == "__main__":
    main()
