# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve settings for the orchestrator's OpenAI-compatible VLM clients."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_VLM_MODEL = "YOUR_VLM_MODEL"
DEFAULT_VLM_BASE_URL = "https://YOUR_VLM_ENDPOINT/v1"
DEFAULT_DASHSCOPE_MODEL = "qwen3-vl-plus"


@dataclass(frozen=True)
class VLMSettings:
    model: str
    base_url: str | None
    api_key: str | None = field(repr=False)

    def client_kwargs(self) -> dict[str, str]:
        settings = {"base_url": self.base_url, "api_key": self.api_key}
        return {name: value for name, value in settings.items() if value}


def _endpoint_base(url: str | None) -> str | None:
    if url is None:
        return None
    return url.rstrip("/").removesuffix("/chat/completions")


def resolve_vlm_settings(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    fallback_base_url: str | None = None,
) -> VLMSettings:
    """Apply explicit settings, environment variables and the project .env."""
    env_file = Path.cwd() / ".env"
    if not env_file.is_file():
        env_file = Path(__file__).resolve().parents[2] / ".env"

    file_values = {}
    if env_file.is_file():
        from dotenv import dotenv_values

        file_values = dotenv_values(env_file, encoding="utf-8-sig")

    def value(name: str) -> str | None:
        return os.environ.get(name) or file_values.get(name)

    dashscope_url = _endpoint_base(value("DASHSCOPE_URL"))
    dashscope_key = value("DASHSCOPE_API_KEY")
    endpoint = _endpoint_base(base_url or value("VLM_BASE_URL"))
    if not endpoint and dashscope_key:
        endpoint = dashscope_url
    use_dashscope = bool(dashscope_url and endpoint == dashscope_url)

    if not model or model == DEFAULT_VLM_MODEL:
        model = value("VLM_MODEL") or (
            DEFAULT_DASHSCOPE_MODEL if use_dashscope else DEFAULT_VLM_MODEL
        )
    key = (
        api_key
        or (dashscope_key if use_dashscope else None)
        or value("VLM_API_KEY")
        or value("OPENAI_API_KEY")
    )
    return VLMSettings(model, endpoint or fallback_base_url, key)
