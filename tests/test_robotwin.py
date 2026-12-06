# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RoboTwin adapter contract tests using mock simulator and policy data."""

from argparse import Namespace
import asyncio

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
        return {"actions": targets[wire["__step"]:]}

    result = run_episode(env, args=episode_args, config={}, seed=13, episode_id="trial-13", infer=infer)

    assert [wire["__step"] for wire in requests] == [0, 2]
    assert {wire["__episode_id"] for wire in requests} == {"trial-13"}
    np.testing.assert_array_equal(env.targets, targets[:3])
    assert env.setup["now_ep_num"] == 1
    assert env.setup["seed"] == 13
    assert env.instruction == episode_args.instruction
    assert result["steps"] == 3
    assert result["success"] is True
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


def test_episode_closes_on_invalid_action_without_stepping(robotwin_obs, episode_args):
    env = FakeRoboTwinTask(robotwin_obs)

    def infer(_wire):
        return {"actions": np.zeros((1, 8))}

    with pytest.raises(ValueError, match="Expected qpos actions"):
        run_episode(env, args=episode_args, config={}, seed=12, episode_id="bad", infer=infer)

    assert env.targets == []
    assert env.closed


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
