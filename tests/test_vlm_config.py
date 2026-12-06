# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for DashScope and generic VLM configuration."""

import os
from unittest.mock import patch

import pytest

from vlm_orchestrator.strategies.base import StrategyContext
from vlm_orchestrator.strategies.subgoal import SubgoalConfig, SubgoalStrategy
from vlm_orchestrator.vlm import OpenAIVLM, PassthroughVLM
from vlm_orchestrator.vlm.config import resolve_vlm_settings


DASHSCOPE_BASE = "https://dashscope.example/compatible-mode/v1"


@pytest.fixture
def dashscope_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (
        "DASHSCOPE_URL", "DASHSCOPE_API_KEY", "VLM_BASE_URL", "VLM_MODEL",
        "VLM_API_KEY", "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        'DASHSCOPE_API_KEY="fixture-key"  # quoted value\n'
        f"DASHSCOPE_URL={DASHSCOPE_BASE}/chat/completions/\n",
        encoding="utf-8-sig",
    )


def test_dashscope_file_configures_public_vlm(dashscope_env):
    with patch("openai.OpenAI") as client:
        vlm = OpenAIVLM()

    assert vlm.model == "qwen3-vl-plus"
    client.assert_called_once_with(base_url=DASHSCOPE_BASE, api_key="fixture-key")
    assert "DASHSCOPE_API_KEY" not in os.environ
    assert "fixture-key" not in repr(resolve_vlm_settings())


def test_shell_overrides_matching_dotenv_entry(dashscope_env, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "shell-key")
    monkeypatch.setenv("VLM_MODEL", "custom-qwen-model")

    settings = resolve_vlm_settings()

    assert settings.model == "custom-qwen-model"
    assert settings.api_key == "shell-key"


def test_subgoal_uses_dashscope_for_direct_calls(dashscope_env):
    strategy = SubgoalStrategy(StrategyContext(vlm=PassthroughVLM()), SubgoalConfig())

    with patch("openai.OpenAI") as client:
        create = client.return_value.chat.completions.create
        choice = create.return_value.choices[0]
        choice.finish_reason = "stop"
        choice.message.content = '{"subgoals": ["pick up the cube"]}'
        response = strategy._vlm_call("Plan a task.", [{"type": "text", "text": "Pick up the cube."}])

    client.assert_called_once_with(base_url=DASHSCOPE_BASE, api_key="fixture-key")
    assert create.call_args.kwargs["model"] == "qwen3-vl-plus"
    assert response == '{"subgoals": ["pick up the cube"]}'


def test_explicit_endpoint_uses_matching_credentials(dashscope_env, monkeypatch):
    monkeypatch.setenv("VLM_MODEL", "shell-model")
    monkeypatch.setenv("OPENAI_API_KEY", "generic-key")

    settings = resolve_vlm_settings(model="explicit-model", base_url="https://other.example/v1")

    assert settings.model == "explicit-model"
    assert settings.base_url == "https://other.example/v1"
    assert settings.api_key == "generic-key"
    assert resolve_vlm_settings(api_key="explicit-key").api_key == "explicit-key"
