# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subgoal strategy — VLM decomposes tasks and monitors progress.

Three ``check_mode`` options control subgoal transitions:

* ``"vlm"``    — VLM progress check every *check_interval* chunks.
* ``"timer"``  — pure timer cycling, no VLM calls after decomposition.
* ``"hybrid"`` — VLM-gated for ordered tasks, timer for unordered.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace

import numpy as np

from vlm_orchestrator.harness import (
    FORMAT_CHECK,
    FORMAT_CHECK_TOOLS,
    FORMAT_DECOMPOSE,
    FORMAT_REASON,
    TOOL_CONTRACT,
    Harness,
    HarnessRuntime,
)
from vlm_orchestrator.protocols.robotwin_tools import (
    TOOL_GUIDANCE,
    TOOL_PROMPT,
    validate_tool,
)
from vlm_orchestrator.vlm import encode_image_b64

from .base import OrchestrationStrategy, SessionState, StrategyContext
from .subgoal_base import (
    CHECK_DONE_SHARED_PROMPT,
    CHECK_DONE_SHARED_PROMPT_VLABENCH,
    DECOMPOSE_SHARED_PROMPT,
    DECOMPOSE_SHARED_PROMPT_VLABENCH,
    MAX_RECYCLES,
    SubgoalBaseStrategy,
    _with_vla_front_cam_note,
    parse_json,
)


def _normalize_subgoals(raw_subgoals: list) -> list[str]:
    """Extract plain instruction strings from a list of subgoal entries.

    The VLM may return subgoals as plain strings::

        ["Pick up the red block and place it in the bin", ...]

    or as structured dicts (especially from the recycle prompt)::

        [{"instruction": "Pick up ...", "target_object": "red block"}, ...]

    This helper normalises both to a flat list of instruction strings
    so that ``state.subgoals`` always contains policy-ready text.
    """
    out: list[str] = []
    for sg in raw_subgoals:
        if isinstance(sg, dict):
            # Prefer 'instruction' key; fall back to full dict repr
            out.append(sg.get("instruction", str(sg)))
        else:
            out.append(str(sg))
    return out

logger = logging.getLogger(__name__)

# ======================================================================
# Prompts
# ======================================================================

_DECOMPOSE_FORMAT_SUFFIX = """

Output ONLY valid JSON (no markdown, no explanation):
{"subgoals": ["first subgoal", "second subgoal", ...], "ordered": true}\
"""

DECOMPOSE_SYSTEM_PROMPT = DECOMPOSE_SHARED_PROMPT + _DECOMPOSE_FORMAT_SUFFIX
DECOMPOSE_SYSTEM_PROMPT_VLABENCH = (
    DECOMPOSE_SHARED_PROMPT_VLABENCH + _DECOMPOSE_FORMAT_SUFFIX
)

CHECK_GUIDANCE = """\
You are monitoring a robot arm's progress on a manipulation task.

You receive two sets of images:
- **BEFORE** images: the scene at the start of this episode, before the \
  robot acted.
- **NOW** images: the current scene.

Compare them and decide what the robot should do next:

1. "continue" — The current step is NOT yet complete.
2. "refine"   — The current step is NOT complete, but the instruction \
   should be updated to better guide the robot. Provide the updated text.
3. "next"     — The current step IS complete. The target object has \
   moved from its BEFORE position to its destination.

IMPORTANT: Only answer "next" if you see clear visual evidence that the \
step is done. When in doubt, say "continue".\
"""

# Identical to the historical prompt; the JSON contract is appended in code.
CHECK_SYSTEM_PROMPT = CHECK_GUIDANCE + FORMAT_CHECK

CHECK_DONE_SYSTEM_PROMPT = CHECK_DONE_SHARED_PROMPT
CHECK_DONE_SYSTEM_PROMPT_VLABENCH = CHECK_DONE_SHARED_PROMPT_VLABENCH


# ======================================================================
# Config
# ======================================================================


@dataclass
class SubgoalConfig:
    """Configuration for the subgoal strategy."""

    check_mode: str = "vlm"
    """``"vlm"`` | ``"timer"`` | ``"hybrid"``."""

    # Sim-step units (was chunks); ratios approximate the previous
    # behavior on pi05 (chunk=8) and remain meaningful for any VLA
    # behind a shim that uses pi0_family with horizon=8.
    check_interval: int = 40
    # Effectively-disabled timeout — advancement is gated on VLM/GT
    # completion checks instead.  Time-based advancement was hurting
    # repetition tasks (forcing the orchestrator to race through
    # subgoals before the VLA could finish each rep) and short tasks
    # alike (preempting the VLA on tasks it would have completed
    # autonomously).  Set explicitly per-run to re-enable.
    subgoal_timeout: int = 9999

    vlm_model: str = "YOUR_VLM_MODEL"
    vlm_temperature: float = 0.0
    vlm_max_tokens: int = 512
    vlm_base_url: str | None = None
    vlm_api_key: str | None = None
    robotwin_tools: bool = False
    harness_dir: str | None = None
    """Optional file-based harness (see ``vlm_orchestrator.harness``)."""


# ======================================================================
# Strategy
# ======================================================================


class SubgoalStrategy(SubgoalBaseStrategy):
    """Decompose instructions into subgoals with periodic VLM monitoring.

    Optionally wraps an *initial strategy* (rewrite / adaptive) that runs
    before decomposition.
    """

    def __init__(
        self,
        ctx: StrategyContext,
        config: SubgoalConfig,
        initial_strategy: OrchestrationStrategy | None = None,
        failure_monitor: str | None = None,
        recovery_mode: str = "template",
        hitl_state=None,
        grasp_seg_mode: str = "gdino_sam2",
        place_seg_mode: str | None = None,
        env_mode: str = "robolab",
        collect_trajectories: str | None = None,
        use_front_camera: bool = False,
        gt_failure_types: set[str] | None = None,
        grasp_topdown_threshold: float | None = None,
        max_grasp_attempts: int | None = None,
        motion_planner: str = "linear",
        stack_mode_enabled: bool = False,
    ):
        super().__init__(
            ctx,
            initial_strategy=initial_strategy,
            failure_monitor=failure_monitor,
            recovery_mode=recovery_mode,
            hitl_state=hitl_state,
            grasp_seg_mode=grasp_seg_mode,
            place_seg_mode=place_seg_mode,
            env_mode=env_mode,
            collect_trajectories=collect_trajectories,
            use_front_camera=use_front_camera,
            gt_failure_types=gt_failure_types,
            grasp_topdown_threshold=grasp_topdown_threshold,
            max_grasp_attempts=max_grasp_attempts,
            motion_planner=motion_planner,
            stack_mode_enabled=stack_mode_enabled,
        )
        self._hx: HarnessRuntime | None = None
        self._hx_extra = ""
        self._hx_reason = ""
        self._hx_meta: dict = {}
        if config.harness_dir:
            harness = Harness.load(config.harness_dir)
            self._hx = HarnessRuntime(harness)
            overrides = {}
            if harness.policy["check_interval"]:
                overrides["check_interval"] = harness.policy["check_interval"]
            if harness.policy["vlm_max_tokens"]:
                overrides["vlm_max_tokens"] = harness.policy["vlm_max_tokens"]
            config = replace(config, **overrides)
            for warning in harness.warnings:
                logger.warning(f"Harness: {warning}")
            logger.info(
                f"Harness loaded from {harness.root} "
                f"(digest {harness.digest}, check_interval={config.check_interval})"
            )
        self.config = config

    # ------------------------------------------------------------------
    # Harness hooks
    # ------------------------------------------------------------------

    def _on_new_episode(self, obs, state, prompt):
        if self._hx is not None:
            self._hx.reset(state.task_slug)
            self._hx.observe(obs, state.episode_step)
            state.log({
                "type": "harness_loaded",
                **self._hx.harness.describe(state.task_slug),
            })
        return super()._on_new_episode(obs, state, prompt)

    def _on_frame(self, obs, state) -> None:
        super()._on_frame(obs, state)
        hx = self._hx
        if hx is None:
            return
        hx.observe(obs, state.episode_step)
        if state.subgoals and hx.stalled(state.episode_step):
            state.step_at_last_check = min(
                state.step_at_last_check,
                state.episode_step - self.config.check_interval,
            )
            state.log({
                "type": "harness_stall_trigger",
                "step": state.episode_step,
            })

    # ------------------------------------------------------------------
    # Hooks: check-mode helpers
    # ------------------------------------------------------------------

    def _should_check(self, state: SessionState) -> bool:
        if self.config.check_mode == "timer":
            return False
        if self.config.check_mode == "hybrid" and not state.subgoals_ordered:
            return False
        return True

    def _get_timeout(self, state: SessionState) -> int:
        return self.config.subgoal_timeout

    # ------------------------------------------------------------------
    # Decomposition
    # ------------------------------------------------------------------

    def _decompose_and_setup(self, obs, state, instruction, image):
        extra = self.ctx.get_vlm_extra_images(obs)
        user_content = self._build_image_message(
            f'Scene instruction: "{instruction}"', image, extra,
        )

        decompose_prompt = (
            DECOMPOSE_SYSTEM_PROMPT_VLABENCH
            if self.ctx.prompt_style == "vlabench"
            else DECOMPOSE_SYSTEM_PROMPT
        )
        if self._hx is not None:
            decompose_prompt = self._hx.harness.prompt(
                "decompose", DECOMPOSE_SHARED_PROMPT, state.task_slug,
            ) + FORMAT_DECOMPOSE
        decompose_prompt = _with_vla_front_cam_note(
            decompose_prompt,
            use_front_camera=bool(
                getattr(self.ctx, "front_image_key", None)
            ),
        )
        t0 = time.time()
        try:
            raw = self._vlm_call(decompose_prompt, user_content)
            elapsed = time.time() - t0
        except Exception as e:
            logger.warning(f"  Decomposition VLM call failed: {e}")
            state.subgoals = [instruction]
            state.subgoals_ordered = False
            state.rewritten_instruction = instruction
            state.log({
                "type": "decompose",
                "instruction": instruction,
                "subgoals": [instruction],
                "ordered": False,
                "fallback": "vlm_call_failed",
                "error": str(e),
            })
            return

        logger.info(f"  Decompose raw ({elapsed:.1f}s): {raw[:500]}")

        parse_error: str | None = None
        try:
            data = parse_json(raw)
            subgoals = data.get("subgoals", [])
            if not isinstance(subgoals, list) or not subgoals:
                raise ValueError("empty or invalid subgoals list")
            subgoals = _normalize_subgoals(subgoals)
            ordered = bool(data.get("ordered", False))
        except (ValueError, KeyError) as e:
            logger.warning(f"  Cannot parse decomposition: {e}")
            subgoals = [instruction]
            ordered = False
            parse_error = str(e)

        state.subgoals = subgoals
        state.subgoals_ordered = ordered

        log_entry = {
            "type": "decompose",
            "instruction": instruction,
            "subgoals": list(subgoals),
            "ordered": ordered,
            "vlm_latency_s": round(elapsed, 2),
        }
        if parse_error is not None:
            log_entry["fallback"] = "parse_failed"
            log_entry["error"] = parse_error
        state.log(log_entry)

        if subgoals:
            state.rewritten_instruction = subgoals[0]
            obs = self.ctx.set_prompt(obs, subgoals[0])
            tag = "ORDERED" if ordered else "UNORDERED"
            logger.info(
                f"Episode {state.episode_id}: "
                f"{len(subgoals)} subgoal(s) [{tag}] "
                f"for: \"{instruction}\""
            )
            for i, sg in enumerate(subgoals):
                logger.info(f"  [{i + 1}/{len(subgoals)}] {sg}")
        else:
            state.rewritten_instruction = instruction

    # ------------------------------------------------------------------
    # VLM check: routes to binary or full
    # ------------------------------------------------------------------

    def _check_subgoal(self, obs, state, image):
        if self.config.check_mode == "hybrid":
            return self._check_binary(obs, state, image)
        if self._hx is None:
            return self._check_full_core(obs, state, image)
        return self._check_full_harness(obs, state, image)

    def _check_full_harness(self, obs, state, image):
        """Run the full check with harness evidence and record its outcome."""
        hx = self._hx
        step = state.episode_step
        budget = obs.get("__step_budget")
        budget = int(budget) if isinstance(budget, (int, float)) and budget > 0 else None
        self._hx_extra = hx.context_text(step, budget)
        self._hx_reason = ""
        first_new = len(state.log_entries)
        subgoal_idx = state.current_subgoal_idx
        obs, state = self._check_full_core(obs, state, image)

        new = state.log_entries[first_new:]
        action = next(
            (e.get("action", "continue") for e in reversed(new)
             if e["type"] == "check"), "continue",
        )
        if state.robotwin_tool is not None:
            hx.consecutive_tools += 1
            if hx.consecutive_tools > hx.policy["max_consecutive_tools"]:
                state.log({
                    "type": "harness_tool_capped",
                    "step": step,
                    "tool": state.robotwin_tool,
                })
                state.robotwin_tool = None
                hx.consecutive_tools = 0
            else:
                action = "tool"
                gap = hx.policy["recheck_after_tool_steps"]
                if gap:
                    state.step_at_last_check = (
                        step + gap - self.config.check_interval
                    )
        else:
            hx.consecutive_tools = 0
        for entry in reversed(new):
            if entry["type"] in ("check", "robotwin_tool_decision"):
                if self._hx_reason:
                    entry["reason"] = self._hx_reason
                break
        state.log({"type": "harness_check", "step": step, **self._hx_meta})
        hx.record(step, subgoal_idx, action, self._hx_reason,
                  state.robotwin_tool, image)
        return obs, state

    def _check_binary(self, obs, state, image):
        """Simplified binary check: done or not done."""
        current_sg = state.subgoals[state.current_subgoal_idx]
        total = len(state.subgoals)

        text = f'Step: "{current_sg}"\nIs this step done?'
        extra = self.ctx.get_vlm_extra_images(obs)
        primary_label, extra_labels = self.ctx.vlm_camera_labels
        user_content = self._build_check_message(
            text, state.initial_image, image, extra,
            initial_extra_images=state.initial_extra_images,
            primary_label=primary_label,
            extra_labels=extra_labels,
        )

        check_prompt = (
            CHECK_DONE_SYSTEM_PROMPT_VLABENCH
            if self.ctx.prompt_style == "vlabench"
            else CHECK_DONE_SYSTEM_PROMPT
        )
        t0 = time.time()
        try:
            raw = self._vlm_call(check_prompt, user_content)
            elapsed = time.time() - t0
        except Exception as e:
            logger.warning(f"  Check VLM call failed: {e}; continuing")
            return obs, state

        logger.info(f"  Check-done raw ({elapsed:.1f}s): {raw[:500]}")

        done = False
        try:
            data = parse_json(raw)
            done = bool(data.get("done", False))
        except ValueError:
            pass

        if done and state.current_subgoal_idx < total - 1:
            self._advance_subgoal(obs, state)
            state.log({
                "type": "check",
                "action": "next",
                "subgoal_idx": state.current_subgoal_idx,
                "instruction": state.rewritten_instruction,
                "vlm_latency_s": round(elapsed, 2),
            })
        elif done:
            if self._recycle_count < MAX_RECYCLES:
                if self._recycle(obs, state, image):
                    obs = self.ctx.set_prompt(
                        obs, state.rewritten_instruction
                    )
                    state.log({
                        "type": "check",
                        "action": "next",
                        "subgoal_idx": state.current_subgoal_idx,
                        "instruction": state.rewritten_instruction,
                        "vlm_latency_s": round(elapsed, 2),
                    })
                    self._store_vlm_check(state, done=True, action="next")
                    return obs, state
            logger.info(
                "  Check-done: DONE on last subgoal, continuing execution"
            )
            state.log({
                "type": "check",
                "action": "next",
                "subgoal_idx": state.current_subgoal_idx,
                "instruction": state.rewritten_instruction,
                "vlm_latency_s": round(elapsed, 2),
            })
        else:
            logger.debug("  Check-done: NOT DONE")
            state.log({
                "type": "check",
                "action": "continue",
                "subgoal_idx": state.current_subgoal_idx,
                "vlm_latency_s": round(elapsed, 2),
            })

        self._store_vlm_check(
            state,
            done=done,
            action="next" if done else "continue",
        )
        return obs, state

    def _check_full_core(self, obs, state, image):
        """Full 3-way check: continue / refine / next."""
        current_sg = state.subgoals[state.current_subgoal_idx]
        total = len(state.subgoals)
        idx = state.current_subgoal_idx + 1

        remaining = state.subgoals[state.current_subgoal_idx + 1:]
        if remaining:
            remaining_str = "Remaining steps after this: " + "; ".join(
                f"[{i}] {s}"
                for i, s in enumerate(remaining, start=idx + 1)
            )
        else:
            remaining_str = "This is the last step."

        text = (
            f'Overall task: "{state.original_instruction}"\n'
            f'Current step ({idx}/{total}): "{current_sg}"\n'
            f"{remaining_str}\n\n"
            f"Look at the scene and decide: continue, refine, or next?"
        )
        use_tools = self.config.robotwin_tools and obs.get("__robotwin_tools") is True
        if use_tools:
            text += " You may also choose a corrective tool."
            feedback = obs.get("__robotwin_tool_result")
            if isinstance(feedback, dict):
                text += f"\nMost recent tool outcome: {json.dumps(feedback)}"
        hx = self._hx
        if hx is not None:
            text += self._hx_extra

        extra = self.ctx.get_vlm_extra_images(obs)
        primary_label, extra_labels = self.ctx.vlm_camera_labels
        user_content = self._build_check_message(
            text, state.initial_image, image, extra,
            initial_extra_images=state.initial_extra_images,
            primary_label=primary_label,
            extra_labels=extra_labels,
        )

        if hx is None:
            base_prompt = CHECK_SYSTEM_PROMPT
        else:
            base_prompt = hx.harness.prompt(
                "check", CHECK_GUIDANCE, state.task_slug,
            ) + FORMAT_CHECK
            if use_tools:
                base_prompt += FORMAT_CHECK_TOOLS
            if hx.policy["reason"]:
                base_prompt += FORMAT_REASON
            if hx.previous_image is not None:
                prev_step, prev_image = hx.previous_image
                user_content[-1:-1] = [
                    {"type": "text", "text": (
                        f"PREVIOUS CHECK — {primary_label} (scene at step {prev_step}):"
                    )},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{encode_image_b64(prev_image)}"
                    }},
                ]
        check_prompt = _with_vla_front_cam_note(
            base_prompt,
            use_front_camera=bool(
                getattr(self.ctx, "front_image_key", None)
            ),
        )
        if use_tools:
            if hx is None:
                check_prompt += TOOL_PROMPT
            else:
                check_prompt += (
                    "\n\n" + hx.harness.prompt("tool", TOOL_GUIDANCE, state.task_slug)
                    + TOOL_CONTRACT
                )
        if hx is not None:
            self._hx_meta = {
                "images": sum(1 for c in user_content if c["type"] == "image_url"),
                "system_chars": len(check_prompt),
                "evidence_chars": len(self._hx_extra),
                "previous_image": hx.previous_image is not None,
                "digest": hx.harness.digest,
            }
        t0 = time.time()
        try:
            raw = self._vlm_call(check_prompt, user_content)
            elapsed = time.time() - t0
        except Exception as e:
            logger.warning(f"  Check VLM call failed: {e}; continuing")
            return obs, state

        logger.info(f"  Check raw ({elapsed:.1f}s): {raw[:500]}")

        try:
            data = parse_json(raw)
            action = data.get("action", "continue")
            if hx is not None:
                self._hx_reason = str(data.get("reason") or "")[:300]
        except ValueError:
            action = "continue"

        if action == "tool" and use_tools:
            state.robotwin_tool = validate_tool(data.get("tool"))
            state.log({
                "type": "robotwin_tool_decision",
                "tool": state.robotwin_tool,
                "step": state.episode_step,
                "subgoal_idx": state.current_subgoal_idx,
                "vlm_latency_s": round(elapsed, 2),
            })
            if state.robotwin_tool is not None:
                self._store_vlm_check(state, done=False, action="tool")
                return obs, state
            action = "continue"

        if action == "next":
            if state.current_subgoal_idx < total - 1:
                self._advance_subgoal(obs, state)
            else:
                if self._recycle_count < MAX_RECYCLES:
                    if self._recycle(obs, state, image):
                        obs = self.ctx.set_prompt(
                            obs, state.rewritten_instruction
                        )
                        self._store_vlm_check(
                            state, done=True, action="next",
                        )
                        state.log({
                            "type": "check",
                            "action": "next",
                            "subgoal_idx": state.current_subgoal_idx,
                            "instruction": state.rewritten_instruction,
                            "vlm_latency_s": round(elapsed, 2),
                        })
                        return obs, state
                logger.info(
                    "  Check: NEXT on last subgoal, continuing execution"
                )

            state.log({
                "type": "check",
                "action": "next",
                "subgoal_idx": state.current_subgoal_idx,
                "instruction": state.rewritten_instruction,
                "vlm_latency_s": round(elapsed, 2),
            })

        elif action == "refine":
            new_instruction = data.get("instruction", current_sg)
            state.rewritten_instruction = new_instruction
            obs = self.ctx.set_prompt(obs, new_instruction)
            state.subgoals[state.current_subgoal_idx] = new_instruction
            logger.info(f'  Check: REFINE -> "{new_instruction}"')
            state.log({
                "type": "check",
                "action": "refine",
                "subgoal_idx": state.current_subgoal_idx,
                "instruction": new_instruction,
                "vlm_latency_s": round(elapsed, 2),
            })

        else:
            logger.debug("  Check: CONTINUE")
            state.log({
                "type": "check",
                "action": "continue",
                "subgoal_idx": state.current_subgoal_idx,
                "vlm_latency_s": round(elapsed, 2),
            })

        self._store_vlm_check(
            state,
            done=action == "next",
            action=action,
        )
        return obs, state

    # ------------------------------------------------------------------
    # Recycling
    # ------------------------------------------------------------------

    def _apply_recycle_subgoals(self, obs, state, data):
        subgoals = _normalize_subgoals(data["subgoals"])

        state.subgoals = subgoals
        state.current_subgoal_idx = 0
        state.rewritten_instruction = subgoals[0]
        # Detection reset, GT config, flush, and subclass hooks are
        # handled by _recycle() after this method returns True.

        logger.info(f"  Recycle: {len(subgoals)} new subgoals")
        for i, sg in enumerate(subgoals):
            logger.info(f"    [{i + 1}] {sg}")

        state.log({
            "type": "recycle",
            "recycle_count": self._recycle_count,
            "new_subgoals": subgoals,
        })
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _store_vlm_check(
        state: SessionState, *, done: bool, action: str,
    ) -> None:
        """Store VLM check result for annotated video."""
        state.vlm_check_result = {"done": done, "action": action}
        state.vlm_check_infer_step = state.infer_count
