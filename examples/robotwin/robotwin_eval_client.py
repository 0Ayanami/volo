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
import math
from numbers import Real
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from vlm_orchestrator.protocols.robotwin_tools import validate_tool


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


def execute_robotwin_tool(env, state: np.ndarray, tool: dict) -> dict:
    """Apply a single validated simulator action and report the measured outcome."""
    arm = tool["arm"]
    arm_index = 0 if arm == "left" else 1
    if state.shape != (14,):
        return {"status": "unsupported_action_shape"}
    if tool["name"] == "set_gripper":
        index = 6 + arm_index * 7
        target = state.copy()
        target[index] = float(tool["position"] == "open")
        env.take_action(target, action_type="qpos")
        actual = float(env.robot.get_normal_real_gripper_val()[arm_index])
        return {
            "status": "executed", "gripper_target": float(target[index]),
            "gripper_actual": round(actual, 4) if math.isfinite(actual) else None,
        }

    pose = np.asarray([env.get_arm_pose("left"), env.get_arm_pose("right")], dtype=np.float64)
    if pose.shape != (2, 7) or not np.isfinite(pose).all():
        return {"status": "invalid_tcp_pose"}
    axis = "xyz".index(tool["axis"])
    pose[arm_index, axis] += tool["centimeters"] / 100
    target = np.column_stack((pose, state[[6, 13]])).flatten()
    env.take_action(target, action_type="ee")
    actual = np.asarray(env.get_arm_pose(arm), dtype=np.float64)[:3]
    distance = float(np.linalg.norm(actual - pose[arm_index, :3]))
    return {"status": "executed", "tcp_target_error_m": round(distance, 4) if math.isfinite(distance) else None}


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


def _episode_report(episode_id: str, seed: int) -> dict:
    return {
        "episode_id": episode_id,
        "seed": seed,
        "steps": 0,
        "step_budget": None,
        "success": False,
        "action_dim": None,
        "inferences": [],
    }


def _record_error(episode: dict, phase: str, exc: Exception) -> None:
    LOGGER.exception("RoboTwin episode %s failed during %s", episode["episode_id"], phase)
    episode.setdefault("error", {
        "phase": phase,
        "step": episode["steps"],
        "type": type(exc).__name__,
        "message": str(exc),
    })
    if not episode["success"]:
        episode["termination"] = "error"


def _record_diagnostics_error(result: dict, phase: str, exc: Exception) -> None:
    LOGGER.exception("Task diagnostics failed during %s for %s", phase, result["episode_id"])
    result.setdefault("task_diagnostics_error", {
        "phase": phase, "step": result["steps"], "message": str(exc),
    })


def _observe_task_state(diagnostic, env, result: dict) -> None:
    if diagnostic is None or "task_diagnostics_error" in result:
        return
    try:
        diagnostic.observe(env, result["steps"])
    except Exception as exc:
        _record_diagnostics_error(result, "observation", exc)


def _save_observation_evidence(output_dir: Path, episode_id: str, first, last) -> dict:
    from PIL import Image

    evidence = {}
    for label, (step, image) in (("first", first), ("last", last)):
        if label == "last" and step == first[0]:
            evidence[label] = evidence["first"]
            break
        path = output_dir / f"{episode_id}_{label}_policy_observation.png"
        Image.fromarray(image).save(path)
        evidence[label] = {"step": step, "path": path.name}
    return evidence


def run_episode(
    env, *, args, config: dict, seed: int, episode_id: str, infer: Callable | None,
    continue_on_error: bool = False, episode_index: int | None = None,
) -> dict:
    """Run one episode, or render the initial cameras and apply one hold action."""
    setup = deepcopy(config)
    setup["save_path"] = str(args.output_dir)
    if episode_index is None:
        episode_index = seed - args.seed
    instruction = args.instruction or args.task.replace("_", " ")
    result = _episode_report(episode_id, seed)
    record_state = getattr(args, "record_task_state", False)
    use_tools = getattr(args, "robotwin_tools", False)
    last_tool = None
    diagnostic = first_image = last_image = None
    if record_state:
        try:
            from .diagnostics import make_task_diagnostics

            diagnostic = make_task_diagnostics(args.task)
        except Exception as exc:
            _record_diagnostics_error(result, "initialization", exc)
    phase = "simulator_setup"
    try:
        env.setup_demo(now_ep_num=episode_index, seed=seed, is_test=True, **setup)
        env.set_instruction(instruction)
        _observe_task_state(diagnostic, env, result)
        horizon = min(env.step_lim, args.max_steps or env.step_lim)
        result["step_budget"] = horizon
        while result["steps"] < horizon and not env.eval_success:
            phase = "observation"
            step = result["steps"]
            wire = build_wire_observation(
                env.get_obs(), instruction=instruction, task_name=args.task,
                episode_id=episode_id, step=step,
            )
            state = wire["observation/state"]
            if use_tools:
                wire["__robotwin_tools"] = True
                if last_tool is not None:
                    wire["__robotwin_tool_result"] = last_tool
            result["action_dim"] = state.size
            wire["__step_budget"] = horizon
            if record_state:
                last_image = (step, wire["observation/image"].copy())
                if first_image is None:
                    first_image = last_image
            if infer is None:
                from PIL import Image

                for camera, key in CAMERA_KEYS.items():
                    Image.fromarray(wire[key]).save(args.output_dir / f"{episode_id}_{camera}.png")
                actions = state[None, :]
            else:
                phase = "policy_inference"
                inference = {"step": step}
                started = time.perf_counter()
                try:
                    response = infer(wire)
                finally:
                    inference["latency_s"] = round(time.perf_counter() - started, 6)
                    result["inferences"].append(inference)
                phase = "action_decode"
                inference.update(
                    instruction=response.get("orchestrator_instruction"),
                    subgoal_index=response.get("orchestrator_subgoal_idx"),
                    subgoals=response.get("orchestrator_subgoals"),
                    failure=response.get("orchestrator_failure"),
                )
                timing = response.get("server_timing")
                infer_ms = timing.get("infer_ms") if isinstance(timing, dict) else None
                if (isinstance(infer_ms, Real) and not isinstance(infer_ms, bool)
                        and math.isfinite(infer_ms) and infer_ms >= 0):
                    inference["vla_server_infer_latency_s"] = round(float(infer_ms) / 1000, 6)
                log_dir = response.get("orchestrator_episode_log_dir")
                if log_dir:
                    result["proxy_episode_log_dir"] = log_dir
                if use_tools and (tool := validate_tool(response.get("orchestrator_robotwin_tool"))) is not None:
                    phase = "simulator_tool"
                    last_tool = {"tool": tool, "step": step}
                    inference["robotwin_tool"] = last_tool
                    last_tool.update(execute_robotwin_tool(env, state, tool))
                    if last_tool["status"] == "executed":
                        result["steps"] += 1
                        _observe_task_state(diagnostic, env, result)
                        continue
                actions = response["actions"]
            phase = "action_decode"
            chunk = validate_actions(actions, state.size)
            phase = "simulator_action"
            for target in chunk[:min(args.replan_steps, horizon - step)]:
                env.take_action(target, action_type="qpos")
                result["steps"] += 1
                _observe_task_state(diagnostic, env, result)
                if env.eval_success:
                    break
            if infer is None:
                break

        result["success"] = bool(env.eval_success)
        if result["success"]:
            result["termination"] = "task_success"
        elif infer is None:
            result["termination"] = "smoke_hold_complete"
        elif horizon < env.step_lim:
            result["termination"] = "step_budget_exhausted"
        else:
            result["termination"] = "task_horizon_exhausted"
    except BaseException as exc:
        try:
            env.close_env()
        except Exception:
            LOGGER.exception("RoboTwin cleanup failed after an episode error")
        if not continue_on_error or not isinstance(exc, Exception):
            raise
        _record_error(result, phase, exc)
    else:
        clear_cache_freq = config.get("clear_cache_freq", 0)
        try:
            if clear_cache_freq and (episode_index + 1) % clear_cache_freq == 0:
                env.close_env(clear_cache=True)
            else:
                env.close_env()
        except Exception as exc:
            if not continue_on_error:
                raise
            _record_error(result, "simulator_cleanup", exc)
    try:
        if diagnostic is not None:
            result["task_diagnostics"] = diagnostic.summary()
        if first_image is not None:
            result["policy_observations"] = _save_observation_evidence(
                args.output_dir, episode_id, first_image, last_image
            )
    except Exception as exc:
        _record_diagnostics_error(result, "summary", exc)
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
    parser.add_argument("--seeds", type=int, nargs="+",
                        help="Explicit simulator seeds in rollout order, overriding --seed and --num-episodes")
    parser.add_argument("--max-steps", type=_positive_int, help="Cap RoboTwin's task horizon")
    parser.add_argument("--replan-steps", type=_positive_int, default=5)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=_positive_int, default=8019)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/robotwin") / datetime.now().strftime("eval-%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Record episode exceptions and attempt the remaining seeds")
    parser.add_argument("--record-task-state", action="store_true",
                        help="Record available task diagnostics and first and last policy views")
    parser.add_argument("--robotwin-tools", action="store_true", help="Execute bounded tool requests from the proxy")
    parser.add_argument("--smoke", action="store_true",
                        help="Render an observation and take one hold action without a policy")
    args = parser.parse_args()
    if not args.robotwin_root:
        parser.error("set --robotwin-root or ROBOTWIN_ROOT")
    if not args.smoke and not (args.instruction or "").strip():
        parser.error("--instruction is required for policy evaluation")
    if args.seeds is None:
        valid_seeds = 0 <= args.seed <= 2**32 - args.num_episodes
        seeds = range(args.seed, args.seed + args.num_episodes)
    else:
        valid_seeds = all(0 <= seed < 2**32 for seed in args.seeds)
        seeds = args.seeds
    if not valid_seeds:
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
        "first_seed": seeds[0],
        "seeds": args.seeds,
        "num_episodes_requested": len(seeds),
        "max_steps": args.max_steps,
        "replan_steps": args.replan_steps,
        "step_unit": "simulator_action" if args.robotwin_tools else "qpos_action",
        "robotwin_tools": args.robotwin_tools,
        "record_task_state": args.record_task_state,
        "episodes": [],
    }

    # RoboTwin task assets still include paths relative to its checkout.
    original_directory = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        task_module = importlib.import_module(f"envs.{args.task}")
        task_class = getattr(task_module, args.task)
        seen_seeds = set()
        for episode_index, seed in enumerate(seeds):
            episode_id = f"{args.task}_{seed}"
            if seed in seen_seeds:
                episode_id = f"{episode_id}_{episode_index}"
            seen_seeds.add(seed)
            result = _episode_report(episode_id, seed)
            policy = nullcontext() if args.smoke else _connect_policy(args.host, args.port)
            phase = "policy_connect"
            started = time.perf_counter()
            try:
                with policy as infer:
                    phase = "simulator_create"
                    env = task_class()
                    phase = "episode"
                    result = run_episode(
                        env, args=args, config=config, seed=seed, episode_id=episode_id,
                        infer=infer, continue_on_error=args.continue_on_error, episode_index=episode_index,
                    )
                    phase = "policy_disconnect"
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                _record_error(result, phase, exc)
            result["elapsed_s"] = round(time.perf_counter() - started, 6)
            report["episodes"].append(result)
            temporary_summary = args.output_dir / "summary.json.tmp"
            temporary_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            temporary_summary.replace(args.output_dir / "summary.json")
            LOGGER.info(
                "Episode %s %s after %d/%s actions in %.2fs",
                episode_id, result["termination"], result["steps"],
                result["step_budget"], result["elapsed_s"],
            )
    finally:
        os.chdir(original_directory)
        sys.path.remove(str(root))


if __name__ == "__main__":
    main()
