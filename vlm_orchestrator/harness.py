# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File-based, versionable harness for the VLM orchestrator.

A harness is a directory of small text files that a reflection step may
rewrite between evaluation rounds::

    policy.json            numeric / boolean knobs (validated, clamped)
    prompts/decompose.md   task decomposition guidance
    prompts/check.md       progress-check guidance
    prompts/tool.md        guidance for the bounded RoboTwin tools
    skills/general.md      reusable manipulation know-how
    skills/<task>.md       task specific stage criteria
    memory/<task>.md       lessons learned in earlier rounds

Nothing here changes behaviour unless ``--harness-dir`` is passed to the
orchestrator.  The output-format contracts (JSON schemas) are always added
by code, so an edited prompt cannot break parsing, and every size and knob
is bounded so edits cannot silently overflow the VLM context.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

PROMPT_NAMES = ("decompose", "check", "tool")

# Hard caps on file sizes (characters).  Memory keeps its newest tail,
# everything else keeps its head.
MAX_CHARS = {"prompt": 6000, "skill": 6000, "memory": 4000}

DEFAULT_POLICY: dict = {
    # Sim steps between progress checks.  None keeps the CLI value.
    "check_interval": None,
    # VLM response budget for checks.  None keeps the strategy default.
    "vlm_max_tokens": None,
    # Extra evidence added to every progress check.
    "context": {
        "progress": False,         # step / budget, steps since last check
        "robot_state": False,      # gripper openness and joint motion
        "previous_image": False,   # primary image from the previous check
        "history": 0,              # number of earlier checks quoted as text
    },
    # Ask for a short "reason" so decisions can be audited and reflected on.
    "reason": False,
    # After a tool call, re-check this many steps later (None = normal cadence).
    "recheck_after_tool_steps": None,
    # Tool calls allowed in a row before control returns to the policy.
    "max_consecutive_tools": 1,
    # Trigger an early check when the arms barely moved.
    "stall_trigger": {
        "enabled": False,
        "window_chunks": 3,        # observations compared
        "min_joint_delta": 0.02,   # radians of summed joint motion
        "min_gap_steps": 25,       # minimum spacing between checks
    },
}

_RANGES = {
    "check_interval": (20, 200),
    "vlm_max_tokens": (64, 1024),
    "history": (0, 6),
    "recheck_after_tool_steps": (1, 50),
    "max_consecutive_tools": (1, 3),
    "window_chunks": (2, 8),
    "min_joint_delta": (0.0, 0.5),
    "min_gap_steps": (1, 200),
}

FORMAT_DECOMPOSE = """

Output ONLY valid JSON (no markdown, no explanation):
{"subgoals": ["first subgoal", "second subgoal", ...], "ordered": true}"""

FORMAT_CHECK = """

Output ONLY valid JSON:
{"action": "continue"}
or {"action": "refine", "instruction": "updated instruction"}
or {"action": "next"}"""

FORMAT_CHECK_TOOLS = """
or {"action": "tool", "tool": {...}} using the tool schema below"""

FORMAT_REASON = """
Add a short "reason" field (at most 40 words) naming the visual evidence \
behind the decision, e.g. {"action": "continue", "reason": "..."}."""

TOOL_CONTRACT = """
Tool schema (one tool per decision):
{"action":"tool","tool":{"name":"set_gripper","arm":"left","position":"close"}}
{"action":"tool","tool":{"name":"move_tcp","arm":"right","axis":"z","centimeters":2}}
arm is left or right. position is open or close. For move_tcp use world axis \
x, y or z (z is up) and centimeters of -4, -2, 2 or 4.
A tool is a single movement, not proof of grasp, placement or task success."""


def _clamp(name: str, value, warnings: list[str]):
    low, high = _RANGES[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        warnings.append(f"{name}: expected a number, got {value!r}")
        return None
    clamped = type(low)(min(max(value, low), high)) if isinstance(low, int) \
        else float(min(max(value, low), high))
    if clamped != value:
        warnings.append(f"{name}: {value!r} clamped to {clamped!r}")
    return clamped


def validate_policy(raw: object) -> tuple[dict, list[str]]:
    """Merge *raw* into the defaults, clamping values and dropping unknowns."""
    warnings: list[str] = []
    policy = deepcopy(DEFAULT_POLICY)
    if not isinstance(raw, dict):
        return policy, ["policy.json is not a JSON object; defaults used"]

    for key, value in raw.items():
        if key not in policy:
            warnings.append(f"unknown policy key {key!r} ignored")
        elif key in ("context", "stall_trigger"):
            if not isinstance(value, dict):
                warnings.append(f"{key}: expected an object")
                continue
            for sub, sub_value in value.items():
                if sub not in policy[key]:
                    warnings.append(f"unknown key {key}.{sub} ignored")
                elif sub in _RANGES:
                    got = _clamp(sub, sub_value, warnings)
                    if got is not None:
                        policy[key][sub] = got
                elif isinstance(sub_value, bool):
                    policy[key][sub] = sub_value
                else:
                    warnings.append(f"{key}.{sub}: expected true/false")
        elif key == "reason":
            if isinstance(value, bool):
                policy[key] = value
            else:
                warnings.append("reason: expected true/false")
        elif value is None:
            policy[key] = None
        else:
            got = _clamp(key, value, warnings)
            if got is not None:
                policy[key] = got
    return policy, warnings


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def _cap(text: str, limit: int, *, keep_tail: bool) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return (text[-limit:] if keep_tail else text[:limit]), True


def _safe_slug(value: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", value or "")


@dataclass
class Harness:
    """A loaded, validated harness directory."""

    root: Path
    policy: dict
    prompts: dict[str, str]
    skills: dict[str, str]
    memory: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    truncated: list[str] = field(default_factory=list)
    digest: str = ""

    @classmethod
    def load(cls, root: str | Path) -> "Harness":
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Harness directory not found: {root}")
        warnings: list[str] = []
        truncated: list[str] = []
        hasher = hashlib.sha256()

        policy_text = _read(root / "policy.json")
        try:
            raw = json.loads(policy_text) if policy_text else {}
        except json.JSONDecodeError as exc:
            raw, _ = {}, warnings.append(f"policy.json is invalid JSON: {exc}")
        policy, policy_warnings = validate_policy(raw)
        warnings += policy_warnings
        hasher.update(policy_text.encode())

        def collect(folder: str, kind: str, keep_tail: bool) -> dict[str, str]:
            files = {}
            for path in sorted((root / folder).glob("*.md")) if (root / folder).is_dir() else []:
                text, was_cut = _cap(_read(path), MAX_CHARS[kind], keep_tail=keep_tail)
                if was_cut:
                    truncated.append(f"{folder}/{path.name}")
                hasher.update(f"{folder}/{path.name}\0{text}".encode())
                if text:
                    files[path.stem] = text
            return files

        prompts = {k: v for k, v in collect("prompts", "prompt", False).items()
                   if k in PROMPT_NAMES}
        skills = collect("skills", "skill", False)
        memory = collect("memory", "memory", True)
        for name in truncated:
            warnings.append(f"{name} exceeded its size cap and was truncated")
        return cls(root, policy, prompts, skills, memory, warnings, truncated,
                   hasher.hexdigest()[:16])

    # ------------------------------------------------------------------
    def _knowledge(self, task: str | None) -> str:
        slug = _safe_slug(task)
        parts = []
        if self.skills.get("general"):
            parts.append("## General skills\n" + self.skills["general"])
        if slug and self.skills.get(slug):
            parts.append(f"## Skills for this task ({slug})\n" + self.skills[slug])
        if slug and self.memory.get(slug):
            parts.append(f"## Lessons from earlier rounds ({slug})\n" + self.memory[slug])
        return ("\n\n" + "\n\n".join(parts)) if parts else ""

    def prompt(self, name: str, default_guidance: str, task: str | None) -> str:
        """Guidance text (file or built-in) followed by skills and memory."""
        guidance = self.prompts.get(name) or default_guidance
        if name == "tool":
            return guidance
        return guidance.rstrip() + self._knowledge(task)

    def describe(self, task: str | None = None) -> dict:
        slug = _safe_slug(task)
        return {
            "root": str(self.root),
            "digest": self.digest,
            "policy": self.policy,
            "prompt_files": sorted(self.prompts),
            "skill_files": sorted(k for k in self.skills if k in ("general", slug)),
            "memory_files": sorted(k for k in self.memory if k == slug),
            "truncated": self.truncated,
            "warnings": self.warnings,
        }


def _arm_motion(prev: np.ndarray, cur: np.ndarray) -> tuple[float, float]:
    delta = cur - prev
    return float(np.linalg.norm(delta[0:6])), float(np.linalg.norm(delta[7:13]))


class HarnessRuntime:
    """Per-episode state the strategy needs to apply a :class:`Harness`."""

    def __init__(self, harness: Harness):
        self.harness = harness
        self.task: str | None = None
        self.reset(None)

    @property
    def policy(self) -> dict:
        return self.harness.policy

    def reset(self, task: str | None) -> None:
        self.task = task
        self.states: list[tuple[int, np.ndarray]] = []
        self.history: list[dict] = []
        self.previous_image: tuple[int, np.ndarray] | None = None
        self.consecutive_tools = 0
        self.last_check_step = 0

    # -- observation ---------------------------------------------------
    def observe(self, obs: dict, step: int) -> None:
        state = obs.get("observation/state")
        if state is None:
            return
        vec = np.asarray(state, dtype=np.float64).reshape(-1)
        if vec.size != 14 or not np.all(np.isfinite(vec)):
            return
        if self.states and self.states[-1][0] == step:
            self.states[-1] = (step, vec)
        else:
            self.states.append((step, vec))
        del self.states[:-64]

    def stalled(self, step: int) -> bool:
        cfg = self.policy["stall_trigger"]
        if not cfg["enabled"] or step - self.last_check_step < cfg["min_gap_steps"]:
            return False
        window = self.states[-cfg["window_chunks"]:]
        if len(window) < cfg["window_chunks"]:
            return False
        moved = sum(sum(_arm_motion(a[1], b[1])) for a, b in zip(window, window[1:]))
        return moved < cfg["min_joint_delta"]

    # -- context for one check ----------------------------------------
    def context_text(self, step: int, budget: int | None) -> str:
        ctx = self.policy["context"]
        lines: list[str] = []
        if ctx["progress"]:
            since = step - self.last_check_step
            used = f" ({100 * step // budget}% of the step budget)" if budget else ""
            of = f" of {budget}" if budget else ""
            lines.append(f"- Step {step}{of}{used}; {since} steps since the previous check.")
        if ctx["robot_state"] and self.states:
            _, now = self.states[-1]
            lines.append(
                f"- Gripper openness (0 closed, 1 open): left {now[6]:.2f}, right {now[13]:.2f}.")
            marks = {"last check": self.last_check_step, "episode start": 0}
            for label, mark in marks.items():
                past = next((s for s in self.states if s[0] >= mark), None)
                if past is not None and past[0] < step:
                    left, right = _arm_motion(past[1], now)
                    lines.append(
                        f"- Joint motion since {label}: left {left:.2f} rad, right {right:.2f} rad.")
        count = ctx["history"]
        if count and self.history:
            lines.append("- Earlier checks (oldest first):")
            for entry in self.history[-count:]:
                text = f"  step {entry['step']}, subgoal {entry['subgoal_idx'] + 1}: {entry['action']}"
                if entry.get("tool"):
                    text += f" {json.dumps(entry['tool'])}"
                if entry.get("reason"):
                    text += f" - {entry['reason']}"
                lines.append(text)
        return ("\n\nEvidence about this episode:\n" + "\n".join(lines)) if lines else ""

    def record(self, step: int, subgoal_idx: int, action: str, reason: str,
               tool: dict | None, image: np.ndarray | None) -> None:
        self.history.append({"step": step, "subgoal_idx": subgoal_idx,
                             "action": action, "reason": reason[:200], "tool": tool})
        del self.history[:-12]
        self.last_check_step = step
        if image is not None and self.policy["context"]["previous_image"]:
            self.previous_image = (step, image.copy())


# ----------------------------------------------------------------------
# Seed harness
# ----------------------------------------------------------------------

def write_seed(destination: str | Path) -> Path:
    """Write a harness that reproduces the built-in behaviour exactly."""
    from vlm_orchestrator.protocols.robotwin_tools import TOOL_GUIDANCE
    from vlm_orchestrator.strategies.subgoal import CHECK_GUIDANCE
    from vlm_orchestrator.strategies.subgoal_base import DECOMPOSE_SHARED_PROMPT

    root = Path(destination)
    (root / "prompts").mkdir(parents=True, exist_ok=True)
    (root / "skills").mkdir(exist_ok=True)
    (root / "memory").mkdir(exist_ok=True)
    (root / "policy.json").write_text(
        json.dumps(DEFAULT_POLICY, indent=2) + "\n", encoding="utf-8")
    for name, text in (("decompose", DECOMPOSE_SHARED_PROMPT),
                       ("check", CHECK_GUIDANCE), ("tool", TOOL_GUIDANCE)):
        (root / "prompts" / f"{name}.md").write_text(text.strip() + "\n", encoding="utf-8")
    (root / "skills" / "general.md").write_text("", encoding="utf-8")
    return root


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Harness utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    seed = sub.add_parser("seed", help="Write a baseline-equivalent harness")
    seed.add_argument("destination")
    check = sub.add_parser("check", help="Load a harness and print what it resolves to")
    check.add_argument("path")
    check.add_argument("--task")
    args = parser.parse_args()
    if args.command == "seed":
        print(write_seed(args.destination))
    else:
        print(json.dumps(Harness.load(args.path).describe(args.task), indent=2))
