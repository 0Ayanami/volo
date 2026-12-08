# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from test_subgoal import MockSubgoalVLM, TestableSubgoalStrategy, _make_obs  # noqa: E402

from vlm_orchestrator.harness import (  # noqa: E402
    FORMAT_CHECK,
    MAX_CHARS,
    Harness,
    validate_policy,
    write_seed,
)
from vlm_orchestrator.strategies.base import SessionState, StrategyContext  # noqa: E402
from vlm_orchestrator.strategies.subgoal import (  # noqa: E402
    CHECK_GUIDANCE,
    CHECK_SYSTEM_PROMPT,
    SubgoalConfig,
)

TOOL = {"name": "set_gripper", "arm": "left", "position": "close"}


def make_harness(tmp_path, policy=None, **files):
    write_seed(tmp_path)
    if policy is not None:
        (tmp_path / "policy.json").write_text(json.dumps(policy))
    for name, text in files.items():
        path = tmp_path / name.replace("__", "/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


class Recorder(TestableSubgoalStrategy):
    def __init__(self, ctx, config, mock):
        super().__init__(ctx, config, mock)
        self.calls = []

    def _vlm_call(self, system_prompt, user_content, max_tokens=None):
        self.calls.append((system_prompt, user_content))
        return super()._vlm_call(system_prompt, user_content)


def make_strategy(harness_dir=None, responses=(), **config):
    mock = MockSubgoalVLM()
    mock.check_responses = list(responses)
    config = SubgoalConfig(check_interval=config.pop("check_interval", 5), subgoal_timeout=9999,
                           harness_dir=str(harness_dir) if harness_dir else None, **config)
    return Recorder(StrategyContext(vlm=mock), config, mock)


def obs_at(step, joints=0.0, grip=1.0, budget=400):
    state = np.full(14, joints)
    state[[6, 13]] = grip
    return {**_make_obs("Lift the block"), "observation/state": state,
            "__step_budget": budget, "__robotwin_tools": True}


def run_step(strategy, state, step, **kwargs):
    state.infer_count += 1
    state.episode_step = step
    obs, state = strategy.process(obs_at(step, **kwargs), state)
    return obs, state


def start(strategy):
    state = SessionState()
    state.task_slug = "handover_block"
    strategy.process(obs_at(0), state)
    return state


# ---- Harness files --------------------------------------------------------

def test_policy_is_clamped_and_unknown_keys_dropped():
    policy, warnings = validate_policy({
        "check_interval": 5, "mystery": 1, "reason": "yes",
        "context": {"history": 99, "progress": True},
        "stall_trigger": {"enabled": True, "min_joint_delta": "x"},
    })
    assert policy["check_interval"] == 20
    assert policy["context"] == {"progress": True, "robot_state": False,
                                 "previous_image": False, "history": 6}
    assert policy["reason"] is False and policy["stall_trigger"]["enabled"] is True
    assert len(warnings) == 5


def test_seed_harness_reproduces_the_builtin_check_prompt(tmp_path):
    harness = Harness.load(write_seed(tmp_path))
    assert harness.prompt("check", "unused", None) + FORMAT_CHECK == CHECK_SYSTEM_PROMPT
    assert CHECK_GUIDANCE.strip() in harness.prompts["check"]
    assert harness.policy["context"]["history"] == 0


def test_skills_and_memory_are_task_scoped_and_bounded(tmp_path):
    make_harness(tmp_path, **{
        "skills__general.md": "G", "skills__handover_block.md": "H", "skills__lift_pot.md": "L",
        "memory__handover_block.md": "old\n" * 2000 + "NEWEST",
    })
    harness = Harness.load(tmp_path)
    text = harness.prompt("check", "guide", "handover_block")
    assert "G" in text and "H" in text
    assert "Skills for this task (handover_block)" in text
    assert "Skills for this task (lift_pot)" not in text
    assert text.endswith("NEWEST") and "memory/handover_block.md" in harness.truncated
    assert len(harness.memory["handover_block"]) == MAX_CHARS["memory"]


def test_digest_changes_with_content(tmp_path):
    first = Harness.load(make_harness(tmp_path)).digest
    make_harness(tmp_path, **{"skills__general.md": "new"})
    assert Harness.load(tmp_path).digest != first


# ---- Behaviour in the strategy -----------------------------------------------

def test_without_a_harness_the_prompt_is_unchanged():
    strategy = make_strategy(responses=[{"action": "continue"}])
    state = start(strategy)
    run_step(strategy, state, 5)
    assert strategy.calls[-1][0] == CHECK_SYSTEM_PROMPT


def test_harness_prompt_evidence_and_previous_image(tmp_path):
    make_harness(
        tmp_path,
        policy={"reason": True, "check_interval": 25,
                "context": {"progress": True, "robot_state": True,
                            "previous_image": True, "history": 3}},
        **{"skills__handover_block.md": "Hand over only once the right gripper holds the block."})
    strategy = make_strategy(tmp_path, responses=[
        {"action": "continue", "reason": "block still on the table"}, {"action": "continue"}])
    state = start(strategy)
    assert strategy.config.check_interval == 25
    run_step(strategy, state, 25, joints=0.1, grip=0.0)
    system, content = strategy.calls[-1]
    text = content[-1]["text"]
    assert "Hand over only once" in system and '"reason"' in system
    assert "Step 25 of 400" in text and "left 0.00, right 0.00" in text
    assert not any("PREVIOUS CHECK" in c.get("text", "") for c in content)

    run_step(strategy, state, 50, joints=0.2)
    content = strategy.calls[-1][1]
    images = [c for c in content if c["type"] == "image_url"]
    assert any("PREVIOUS CHECK" in c.get("text", "") for c in content) and len(images) == 3
    assert "continue - block still on the table" in content[-1]["text"]
    entries = {e["type"]: e for e in state.log_entries}
    assert entries["harness_loaded"]["digest"] == strategy._hx.harness.digest
    checks = [e for e in state.log_entries if e["type"] == "check"]
    assert checks[0]["reason"] == "block still on the table"
    meta = [e for e in state.log_entries if e["type"] == "harness_check"]
    assert meta[1]["previous_image"] is True and meta[1]["images"] == 3


def test_tool_prompt_uses_harness_guidance_and_contract(tmp_path):
    make_harness(tmp_path, **{"prompts__tool.md": "Only grip when the jaws surround the handle."})
    strategy = make_strategy(tmp_path, responses=[{"action": "continue"}], robotwin_tools=True)
    state = start(strategy)
    run_step(strategy, state, 5)
    system = strategy.calls[-1][0]
    assert "Only grip when the jaws" in system and '"name":"move_tcp"' in system
    assert '"action": "tool"' in system


def test_consecutive_tools_are_capped_and_recheck_is_scheduled(tmp_path):
    make_harness(tmp_path, policy={"recheck_after_tool_steps": 1, "max_consecutive_tools": 2})
    tool = {"action": "tool", "tool": TOOL}
    strategy = make_strategy(tmp_path, responses=[tool, tool, tool], robotwin_tools=True)
    state = start(strategy)
    state.robotwin_tool = None
    _, state = run_step(strategy, state, 5)
    assert state.robotwin_tool == TOOL
    state.robotwin_tool = None          # the proxy clears it each call
    _, state = run_step(strategy, state, 6)   # re-check one step after the tool
    assert state.robotwin_tool == TOOL
    state.robotwin_tool = None
    _, state = run_step(strategy, state, 7)
    assert state.robotwin_tool is None
    assert any(e["type"] == "harness_tool_capped" for e in state.log_entries)


def test_stalled_arms_trigger_an_early_check(tmp_path):
    make_harness(tmp_path, policy={"check_interval": 100, "stall_trigger": {
        "enabled": True, "window_chunks": 3, "min_joint_delta": 0.05, "min_gap_steps": 25}})
    strategy = make_strategy(tmp_path, check_interval=100)
    state = start(strategy)
    before = len(strategy.calls)
    run_step(strategy, state, 25)          # two observations: not enough history
    assert len(strategy.calls) == before
    run_step(strategy, state, 50)          # three still observations -> stalled
    assert len(strategy.calls) == before + 1
    assert any(e["type"] == "harness_stall_trigger" for e in state.log_entries)


def test_moving_arms_do_not_trigger(tmp_path):
    make_harness(tmp_path, policy={"check_interval": 100, "stall_trigger": {"enabled": True}})
    strategy = make_strategy(tmp_path, check_interval=100)
    state = start(strategy)
    before = len(strategy.calls)
    for i, step in enumerate((25, 50, 75, 99)):
        run_step(strategy, state, step, joints=0.3 * (i + 1))
    assert len(strategy.calls) == before
