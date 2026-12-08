# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RoboTwin adapter contract tests using mock simulator and policy data."""

from argparse import Namespace
import asyncio
import json

import numpy as np
import pytest
from websockets.asyncio.server import serve

from examples.robotwin.robotwin_eval_client import (
    _connect_policy,
    build_wire_observation,
    load_task_config,
    run_episode,
    validate_actions,
)
from scripts.summarize_robotwin_eval import summarize_run
from vlm_orchestrator.protocols.openpi_ws import OpenpiWsSession
from vlm_orchestrator.proxy import OrchestratorProxy, ProxyConfig
from vlm_orchestrator.utils import codec


@pytest.fixture
def robotwin_obs():
    camera_colors = {
        "head_camera": (17, 23, 31),
        "left_camera": (37, 41, 43),
        "right_camera": (47, 53, 59),
    }
    return {
        "observation": {
            camera: {"rgb": np.broadcast_to(color, (12, 16, 3)).astype(np.uint8)}
            for camera, color in camera_colors.items()
        },
        "joint_action": {"vector": np.linspace(-0.5, 0.5, 14)},
    }


def make_wire_observation(robotwin_obs):
    return build_wire_observation(
        robotwin_obs,
        instruction="Hit the block with the hammer",
        task_name="beat_block_hammer",
        episode_id="trial-12",
        step=4,
    )


def test_wire_observation_preserves_three_rgb_cameras_and_joint_order(robotwin_obs):
    wire = codec.unpackb(codec.packb(make_wire_observation(robotwin_obs)))

    for wire_key, camera in (
        ("observation/image", "head_camera"),
        ("observation/wrist_image_left", "left_camera"),
        ("observation/wrist_image_right", "right_camera"),
    ):
        image = wire[wire_key]
        assert image.ndim == 3 and image.shape[-1] == 3
        assert image.dtype == np.uint8
        np.testing.assert_array_equal(
            image[0, 0], robotwin_obs["observation"][camera]["rgb"][0, 0]
        )

    assert wire["observation/state"].dtype == np.float32
    np.testing.assert_allclose(wire["observation/state"], robotwin_obs["joint_action"]["vector"])
    assert wire["prompt"] == "Hit the block with the hammer"
    assert wire["__episode_id"] == "trial-12"
    assert wire["__task_slug"] == "beat_block_hammer"
    assert wire["__step"] == 4


def test_wire_observation_requires_both_wrist_cameras(robotwin_obs):
    del robotwin_obs["observation"]["right_camera"]

    with pytest.raises(ValueError, match=r"right_camera\.rgb"):
        make_wire_observation(robotwin_obs)


def test_action_chunk_preserves_targets():
    targets = np.linspace(-1.0, 1.0, 28).reshape(2, 14)

    actions = validate_actions(targets, action_dim=14)

    assert actions.shape == (2, 14)
    np.testing.assert_allclose(actions, targets)


def test_single_action_is_a_one_row_chunk():
    target = np.linspace(-1.0, 1.0, 14)

    actions = validate_actions(target, action_dim=14)

    assert actions.shape == (1, 14)
    np.testing.assert_allclose(actions[0], target)


@pytest.mark.parametrize(
    "targets",
    [np.zeros((0, 14)), np.zeros((2, 8)), np.zeros((1, 2, 14)), np.full((1, 14), np.nan)],
)
def test_action_chunk_rejects_invalid_policy_output(targets):
    with pytest.raises(ValueError):
        validate_actions(targets, action_dim=14)


@pytest.mark.parametrize("config_path", ["task_config", "env_cfg/task_config"])
def test_load_task_config_enables_policy_observations(tmp_path, config_path):
    tasks = tmp_path / "envs"
    configs = tmp_path / config_path
    embodiment = tmp_path / "assets" / "aloha-agilex"
    for directory in (tasks, configs, embodiment):
        directory.mkdir(parents=True)
    (tasks / "beat_block_hammer.py").touch()
    (embodiment / "config.yml").write_text("sample_embodiment_field: 1\n", encoding="utf-8")
    (configs / "_embodiment_config.yml").write_text(
        "aloha-agilex:\n  file_path: assets/aloha-agilex\n", encoding="utf-8"
    )
    (configs / "_camera_config.yml").write_text("D435: {h: 240, w: 320}\n", encoding="utf-8")
    (configs / "demo_clean.yml").write_text(
        "embodiment: [aloha-agilex]\n"
        "camera: {head_camera_type: D435, collect_wrist_camera: false}\n"
        "data_type: {rgb: false, qpos: false}\n",
        encoding="utf-8",
    )

    config = load_task_config(tmp_path, "beat_block_hammer", "demo_clean")

    assert config["dual_arm_embodied"] is True
    assert config["left_embodiment_config"] == config["right_embodiment_config"]
    assert config["left_embodiment_config"]["sample_embodiment_field"] == 1
    assert config["head_camera_h"] == 240
    assert config["head_camera_w"] == 320
    assert config["camera"]["collect_head_camera"] is True
    assert config["camera"]["collect_wrist_camera"] is True
    assert config["data_type"] == {"rgb": True, "qpos": True}
    assert config["eval_mode"] is True
    assert config["save_data"] is False


class FakeRoboTwinTask:
    step_lim = 7

    def __init__(self, observation, success_after=None):
        self.observation = observation
        self.success_after = success_after
        self.eval_success = False
        self.targets = []
        self.closed = False

    def setup_demo(self, **kwargs):
        self.setup = kwargs

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_obs(self):
        return self.observation

    def take_action(self, target, *, action_type):
        assert action_type == "qpos"
        self.targets.append(target)
        self.eval_success = len(self.targets) == self.success_after

    def close_env(self):
        self.closed = True


@pytest.fixture
def episode_args(tmp_path):
    return Namespace(
        output_dir=tmp_path,
        seed=12,
        task="beat_block_hammer",
        instruction="Hit the block with the hammer",
        max_steps=5,
        replan_steps=2,
    )


def test_policy_episode_replans_and_stops_at_success(robotwin_obs, episode_args):
    env = FakeRoboTwinTask(robotwin_obs, success_after=3)
    requests = []
    targets = np.arange(56, dtype=np.float32).reshape(4, 14) / 100

    def infer(wire):
        requests.append(wire)
        return {
            "actions": targets[wire["__step"]:],
            "server_timing": {"infer_ms": 12.5 if wire["__step"] == 0 else "invalid"},
        }

    result = run_episode(env, args=episode_args, config={}, seed=13, episode_id="trial-13", infer=infer)

    assert [wire["__step"] for wire in requests] == [0, 2]
    assert {wire["__episode_id"] for wire in requests} == {"trial-13"}
    np.testing.assert_array_equal(env.targets, targets[:3])
    assert env.setup["now_ep_num"] == 1
    assert env.setup["seed"] == 13
    assert env.instruction == episode_args.instruction
    assert result["steps"] == 3
    assert result["success"] is True
    assert result["inferences"][0]["vla_server_infer_latency_s"] == 0.0125
    assert "vla_server_infer_latency_s" not in result["inferences"][1]
    assert env.closed


def test_smoke_episode_applies_one_hold_and_saves_camera_images(robotwin_obs, episode_args):
    env = FakeRoboTwinTask(robotwin_obs)

    result = run_episode(env, args=episode_args, config={}, seed=12, episode_id="smoke", infer=None)

    assert result["steps"] == 1
    np.testing.assert_allclose(env.targets[0], robotwin_obs["joint_action"]["vector"])
    assert sorted(path.name for path in episode_args.output_dir.iterdir()) == [
        "smoke_head_camera.png",
        "smoke_left_camera.png",
        "smoke_right_camera.png",
    ]
    assert env.closed


def test_opt_in_tool_uses_one_native_step_before_reobserving(robotwin_obs, episode_args):
    from types import SimpleNamespace

    env = FakeRoboTwinTask(robotwin_obs, success_after=2)
    env.robot = SimpleNamespace(get_normal_real_gripper_val=lambda: [0.8, 1.0])
    episode_args.robotwin_tools = True
    command = {"name": "set_gripper", "arm": "right", "position": "close"}
    calls = []

    def infer(wire):
        calls.append(wire)
        if wire["__step"] == 0:
            return {"orchestrator_robotwin_tool": command, "actions": np.ones((1, 14))}
        return {"actions": np.ones((1, 14))}

    result = run_episode(env, args=episode_args, config={}, seed=12, episode_id="tool", infer=infer)
    assert [wire["__step"] for wire in calls] == [0, 1]
    assert all(wire["__robotwin_tools"] is True for wire in calls)
    actual = env.targets[0]
    np.testing.assert_array_equal(actual[:13], robotwin_obs["joint_action"]["vector"][:13])
    assert actual[13] == 0
    assert calls[1]["__robotwin_tool_result"]["tool"] == command
    assert result["inferences"][0]["robotwin_tool"]["status"] == "executed"
    assert result["termination"] == "task_success"


def test_tcp_tool_rejects_unbounded_distance_and_preserves_other_arm():
    from types import SimpleNamespace

    from examples.robotwin.robotwin_eval_client import execute_robotwin_tool
    from vlm_orchestrator.protocols.robotwin_tools import validate_tool

    pose = {"left": [0, 0, 1, 1, 0, 0, 0], "right": [1, 0, 2, 1, 0, 0, 0]}
    calls = []
    env = SimpleNamespace(
        get_arm_pose=pose.__getitem__,
        take_action=lambda target, *, action_type: calls.append((target, action_type)),
    )
    request = {"name": "move_tcp", "arm": "right", "axis": "z", "centimeters": 2}
    assert validate_tool({**request, "centimeters": 40}) is None
    assert validate_tool({**request, "centimeters": True}) is None
    result = execute_robotwin_tool(env, np.ones(14), validate_tool(request))
    target, action_type = calls[0]
    assert action_type == "ee"
    np.testing.assert_allclose(target[:7], pose["left"])
    np.testing.assert_allclose(target[8:15], [1, 0, 2.02, 1, 0, 0, 0])
    assert result["tcp_target_error_m"] == 0.02


def test_episode_closes_on_invalid_action_without_stepping(robotwin_obs, episode_args):
    env = FakeRoboTwinTask(robotwin_obs)

    def infer(_wire):
        return {"actions": np.zeros((1, 8))}

    with pytest.raises(ValueError, match="Expected qpos actions"):
        run_episode(env, args=episode_args, config={}, seed=12, episode_id="bad", infer=infer)

    assert env.targets == []
    assert env.closed


def test_continued_episode_records_first_observable_inference_error(robotwin_obs, episode_args):
    env = FakeRoboTwinTask(robotwin_obs)

    def infer(wire):
        if wire["__step"] == 2:
            raise RuntimeError("mock policy disconnected")
        return {
            "actions": np.zeros((2, 14)),
            "orchestrator_instruction": "Pick up the hammer",
            "orchestrator_subgoal_idx": 0,
        }

    result = run_episode(
        env, args=episode_args, config={}, seed=100003, episode_id="trial-2", infer=infer,
        continue_on_error=True, episode_index=1,
    )

    assert env.setup["now_ep_num"] == 1
    assert result["steps"] == 2
    assert result["step_budget"] == 5
    assert result["termination"] == "error"
    assert result["error"] == {
        "phase": "policy_inference", "step": 2, "type": "RuntimeError",
        "message": "mock policy disconnected",
    }
    assert [row["step"] for row in result["inferences"]] == [0, 2]
    assert result["inferences"][0]["instruction"] == "Pick up the hammer"
    assert env.closed


def test_budget_exhaustion_records_effective_step_limit(robotwin_obs, episode_args):
    env = FakeRoboTwinTask(robotwin_obs)

    def infer(_wire):
        return {"actions": np.zeros((2, 14))}

    result = run_episode(
        env, args=episode_args, config={}, seed=12, episode_id="budget", infer=infer,
    )

    assert result["termination"] == "step_budget_exhausted"
    assert result["steps"] == result["step_budget"] == 5
    assert result["success"] is False
    assert "error" not in result


def test_summary_joins_usage_before_policy_response_and_preserves_unknown_cost(tmp_path):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "summary.json").write_text(json.dumps({
        "task": "beat_block_hammer", "task_config": "demo_clean", "num_episodes_requested": 2,
        "episodes": [
            {"episode_id": "hammer_1", "seed": 1, "steps": 5, "success": True,
             "termination": "task_success", "inferences": [{"vla_server_infer_latency_s": 0.33}]},
            {"episode_id": "hammer_2", "seed": 2, "steps": 0, "success": False,
             "termination": "error", "error": {"phase": "policy_inference"}},
        ],
    }), encoding="utf-8")
    for index, usage in enumerate((112, None), start=1):
        proxy_dir = tmp_path / "proxy" / "beat_block_hammer" / f"episode_{index}"
        proxy_dir.mkdir(parents=True)
        (proxy_dir / "metadata.json").write_text(
            json.dumps({"client_episode_id": f"hammer_{index}"}), encoding="utf-8"
        )
        (proxy_dir / "vlm_api_calls.jsonl").write_text(json.dumps({
            "model": "qwen-test", "status": "ok" if usage is not None else "error",
            "total_tokens": usage, "latency_s": 0.35,
        }) + "\n", encoding="utf-8")

    report = summarize_run(tmp_path)

    assert report["episodes_scored"] == 1
    assert report["episodes_with_errors"] == 1
    assert report["completion_rate"] == 1
    assert report["completion_rate_requested"] == 0.5
    assert report["vla_server_infer"]["p95_s"] == 0.33
    assert report["vlm_calls_without_episode_result"] == 0
    assert report["vlm_usage"]["total_tokens_reported"] == 112
    assert report["vlm_usage"]["calls_without_reported_usage"] == 1
    assert report["episodes"][1]["vlm_usage"]["total_tokens_reported"] is None


def test_aloha_policy_roundtrip_through_websocket_proxy(robotwin_obs, episode_args):
    host = "127.0.0.1"
    env = FakeRoboTwinTask(robotwin_obs, success_after=1)
    policy_targets = np.linspace(-0.3, 0.3, 14, dtype=np.float32).reshape(1, 14)
    requests = []

    async def serve_policy(socket):
        await socket.send(codec.packb({"model": "fake-aloha"}))
        requests.append(codec.unpackb(await socket.recv()))
        await socket.send(codec.packb({"actions": policy_targets}))
        await socket.wait_closed()

    def evaluate(port):
        with _connect_policy(host, port) as infer:
            return run_episode(
                env, args=episode_args, config={}, seed=12, episode_id="roundtrip", infer=infer
            )

    async def roundtrip():
        async with serve(serve_policy, host, 0) as policy:
            proxy = OrchestratorProxy(ProxyConfig(
                vla_host=host,
                vla_port=policy.sockets[0].getsockname()[1],
                image_key="observation/image",
                vla_obs_key_remap="robotwin-aloha",
            ))

            async def serve_proxy(socket):
                await proxy._handle_session(OpenpiWsSession(socket))

            async with serve(serve_proxy, host, 0) as frontend:
                port = frontend.sockets[0].getsockname()[1]
                return await asyncio.wait_for(asyncio.to_thread(evaluate, port), timeout=15)

    result = asyncio.run(roundtrip())

    assert result["success"] is True
    np.testing.assert_array_equal(env.targets, policy_targets)
    inputs, = requests
    assert inputs.keys() == {"images", "state", "prompt"}
    assert inputs["prompt"] == episode_args.instruction
    np.testing.assert_allclose(inputs["state"], robotwin_obs["joint_action"]["vector"])
    for policy_camera, simulator_camera in (
        ("cam_high", "head_camera"),
        ("cam_left_wrist", "left_camera"),
        ("cam_right_wrist", "right_camera"),
    ):
        image = inputs["images"][policy_camera]
        assert image.shape == (3, 12, 16)
        assert image.dtype == np.uint8
        np.testing.assert_array_equal(
            image[:, 0, 0], robotwin_obs["observation"][simulator_camera]["rgb"][0, 0]
        )
