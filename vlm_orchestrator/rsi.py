# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reflection-driven, versioned improvement of a file-based harness.

One task is evaluated with harness ``v0``.  A reflection model then reads the
rollout evidence and proposes edits to the harness files; the edited copy is
stored as a new immutable version and evaluated on the same task and seeds.
A version is only kept as the new best when it beats the previous best, so a
worse edit never replaces the working harness (implicit rollback).  Success
count is compared first; when it ties, step efficiency and wall time decide.

Everything is stored under one experiment directory::

    versions/v0, v1, ...   immutable harness snapshots (+ patch.json)
    evals/v0, v1, ...      per-version evaluation job and result.json
    state.json             rounds, scores and the current best version
    evolution_log.jsonl    one line per round
    best_version.txt       name of the best version so far
    rsi_report.md          human readable summary
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from vlm_orchestrator.harness import MAX_CHARS, validate_policy, write_seed

DIGEST_CHARS = 9000
TIMELINE_LINES = 26


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------

@dataclass
class Score:
    episodes: int = 0
    successes: int = 0
    valid: bool = False
    mean_steps: float = 0.0           # failures count their full step usage
    mean_success_steps: float | None = None
    mean_elapsed_s: float = 0.0
    vlm_calls: int = 0
    vlm_tokens: int = 0
    tool_calls: int = 0
    per_seed: dict = field(default_factory=dict)
    problem: str | None = None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def score_run(run_dir: Path, expected_seeds: list[int]) -> Score:
    summary_path = run_dir / "eval" / "summary.json"
    if not summary_path.is_file():
        return Score(problem=f"missing {summary_path}")
    episodes = json.loads(summary_path.read_text(encoding="utf-8"))["episodes"]
    score = Score(episodes=len(episodes))
    problems = []
    if sorted(e["seed"] for e in episodes) != sorted(expected_seeds):
        problems.append("episodes do not match the requested seeds")
    steps, ok_steps, elapsed = [], [], []
    for episode in episodes:
        if episode.get("error"):
            problems.append(f"seed {episode['seed']}: {episode['error'].get('type')}")
        score.successes += bool(episode["success"])
        steps.append(episode["steps"])
        if episode["success"]:
            ok_steps.append(episode["steps"])
        elapsed.append(episode.get("elapsed_s") or 0.0)
        score.tool_calls += sum(1 for i in episode.get("inferences", []) if i.get("robotwin_tool"))
        score.per_seed[str(episode["seed"])] = {
            "success": bool(episode["success"]), "steps": episode["steps"],
            "budget": episode.get("step_budget"),
        }
        log_dir = episode.get("proxy_episode_log_dir")
        if log_dir:
            for call in _read_jsonl(Path(log_dir) / "vlm_api_calls.jsonl"):
                score.vlm_calls += 1
                score.vlm_tokens += call.get("total_tokens") or 0
    if steps:
        score.mean_steps = sum(steps) / len(steps)
        score.mean_elapsed_s = sum(elapsed) / len(elapsed)
    score.mean_success_steps = sum(ok_steps) / len(ok_steps) if ok_steps else None
    score.valid = not problems and bool(episodes)
    score.problem = "; ".join(problems) or None
    return score


def is_better(new: Score, best: Score, min_gain: float) -> tuple[bool, str]:
    """Success count first, then step efficiency, then wall time."""
    if not new.valid:
        return False, f"invalid evaluation ({new.problem})"
    if new.successes != best.successes:
        won = new.successes > best.successes
        return won, f"successes {best.successes} -> {new.successes}"
    if best.mean_steps > 0:
        gain = (best.mean_steps - new.mean_steps) / best.mean_steps
        if abs(gain) >= min_gain:
            return gain > 0, (f"equal successes; mean steps "
                              f"{best.mean_steps:.0f} -> {new.mean_steps:.0f} ({gain:+.1%})")
    if best.mean_elapsed_s > 0:
        gain = (best.mean_elapsed_s - new.mean_elapsed_s) / best.mean_elapsed_s
        if abs(gain) >= min_gain:
            return gain > 0, (f"equal successes and steps; wall time "
                              f"{best.mean_elapsed_s:.0f}s -> {new.mean_elapsed_s:.0f}s ({gain:+.1%})")
    return False, "no meaningful improvement"


# ----------------------------------------------------------------------
# Evidence
# ----------------------------------------------------------------------

def digest_run(run_dir: Path, label: str) -> tuple[str, list[Path]]:
    """Compact text description of every episode, plus key frame paths."""
    summary = json.loads((run_dir / "eval" / "summary.json").read_text(encoding="utf-8"))
    parts, images = [f"### Evidence: {label}"], []
    for episode in summary["episodes"]:
        verdict = "SUCCEEDED" if episode["success"] else "FAILED"
        head = (f"Episode seed={episode['seed']}: {verdict} using {episode['steps']}"
                f"/{episode.get('step_budget')} steps ({episode.get('termination')}).")
        lines = [head]
        log_dir = episode.get("proxy_episode_log_dir")
        events = _read_jsonl(Path(log_dir) / "rewrites.jsonl") if log_dir else []
        for event in events:
            if event["type"] == "decompose":
                lines.append(f"  subgoals: {event.get('subgoals')}")
        timeline, last_instruction = [], None
        checks = [e for e in events if e["type"] in ("check", "robotwin_tool_decision",
                                                     "harness_stall_trigger", "harness_tool_capped")]
        steps_of_checks = [e["step"] for e in events if e["type"] == "harness_check"]
        check_index = 0
        for e in checks:
            if e["type"] == "check":
                where = (f"step {steps_of_checks[check_index]}"
                         if check_index < len(steps_of_checks) else f"check #{check_index + 1}")
                check_index += 1
                text = f"  {where}: {e.get('action')} (subgoal {e.get('subgoal_idx', 0) + 1})"
                if e.get("reason"):
                    text += f" because {e['reason']}"
            elif e["type"] == "robotwin_tool_decision":
                text = f"  step {e.get('step')}: tool {json.dumps(e.get('tool'))}"
                if e.get("reason"):
                    text += f" because {e['reason']}"
            else:
                text = f"  step {e.get('step')}: {e['type']}"
            timeline.append(text)
        for inference in episode.get("inferences", []):
            tool = inference.get("robotwin_tool")
            if tool:
                timeline.append(f"  step {tool.get('step')}: tool outcome "
                                f"{json.dumps({k: v for k, v in tool.items() if k != 'tool'})}")
            instruction = inference.get("instruction")
            if instruction and instruction != last_instruction:
                timeline.append(f"  step {inference['step']}: policy instruction -> {instruction!r}")
                last_instruction = instruction
        if len(timeline) > TIMELINE_LINES:
            timeline = timeline[:TIMELINE_LINES // 2] + ["  ..."] + timeline[-TIMELINE_LINES // 2:]
        lines += timeline or ["  (no checks were logged)"]
        diagnostics = episode.get("task_diagnostics")
        if diagnostics:
            lines.append("  physical diagnostics: " + json.dumps(diagnostics)[:500])
        parts.append("\n".join(lines))
        if not episode["success"]:
            evidence = episode.get("policy_observations") or {}
            for key in ("last", "first"):
                name = (evidence.get(key) or {}).get("path")
                if name and (run_dir / "eval" / name).is_file():
                    images.append(run_dir / "eval" / name)
                    break
    text = "\n\n".join(parts)
    return text[:DIGEST_CHARS], images


# ----------------------------------------------------------------------
# Versions and edits
# ----------------------------------------------------------------------

def allowed_files(task: str) -> list[str]:
    return ["policy.json", "prompts/decompose.md", "prompts/check.md", "prompts/tool.md",
            "skills/general.md", f"skills/{task}.md", f"memory/{task}.md"]


def _limit_for(relative: str) -> int | None:
    folder = relative.split("/")[0]
    return {"prompts": MAX_CHARS["prompt"], "skills": MAX_CHARS["skill"],
            "memory": MAX_CHARS["memory"]}.get(folder)


def _merge_policy(base: dict, patch: dict) -> dict:
    merged = dict(base)
    for key, value in patch.items():
        if key in ("context", "stall_trigger") and isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def apply_edits(parent: Path, child: Path, edits: object, task: str) -> tuple[list[str], list[str]]:
    """Copy *parent* to *child* and apply whitelisted, bounded edits."""
    if child.exists():
        raise FileExistsError(f"{child} already exists; versions are immutable")
    shutil.copytree(parent, child)
    applied, errors = [], []
    if not isinstance(edits, list) or not edits:
        return applied, ["no edits were proposed"]
    allowed = set(allowed_files(task))
    for edit in edits[:3]:
        relative = edit.get("file") if isinstance(edit, dict) else None
        content = edit.get("content") if isinstance(edit, dict) else None
        if relative not in allowed:
            errors.append(f"{relative!r} is not an editable file")
            continue
        if relative == "policy.json":
            if isinstance(content, dict):
                raw_patch = content
            elif isinstance(content, str):
                try:
                    raw_patch = json.loads(content)
                except json.JSONDecodeError as exc:
                    errors.append(f"policy.json: invalid JSON ({exc})")
                    continue
            else:
                errors.append("policy.json: content must be a JSON object or string")
                continue
            if not isinstance(raw_patch, dict):
                errors.append("policy.json: content must be a JSON object")
                continue
            parent_policy_path = parent / "policy.json"
            base_raw = {}
            if parent_policy_path.is_file():
                try:
                    base_raw = json.loads(parent_policy_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    base_raw = {}
            base_policy, _ = validate_policy(base_raw)
            policy, warnings = validate_policy(_merge_policy(base_policy, raw_patch))
            errors += [f"policy.json: {w}" for w in warnings]
            content = json.dumps(policy, indent=2) + "\n"
        else:
            if not isinstance(content, str):
                errors.append(f"{relative}: content must be text")
                continue
            limit = _limit_for(relative)
            if limit and len(content) > limit:
                errors.append(f"{relative}: {len(content)} characters exceeds the {limit} limit")
                continue
            content = content.strip() + "\n"
        target = child / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        applied.append(relative)
    if len(edits) > 3:
        errors.append("only the first 3 edits were considered")
    return applied, errors


def read_harness_text(root: Path) -> str:
    chunks = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "patch.json"
                       and p.name != "hypothesis.md"):
        relative = path.relative_to(root).as_posix()
        body = path.read_text(encoding="utf-8").strip() or "(empty)"
        chunks.append(f"--- {relative} ---\n{body}")
    return "\n\n".join(chunks)


# ----------------------------------------------------------------------
# Reflection
# ----------------------------------------------------------------------

SYSTEM_PROMPT = """\
You improve the "harness" of a robot manipulation system. A cloud VLM watches a \
low-level action policy (a VLA) work on a simulated RoboTwin task. The VLM \
splits the task into subgoals, periodically checks progress and decides \
whether to continue, refine the instruction, move to the next subgoal, or (when \
tools are enabled) issue one bounded corrective tool. The harness is a small set \
of text files that steer this VLM. After each evaluation round you read the \
evidence and edit those files. The same task and seeds are evaluated again; an \
edit that does not help is rolled back, so make targeted changes you can justify.

Editable files (give the FULL new content of each file you change):
- prompts/decompose.md : guidance for splitting the task into subgoals
- prompts/check.md     : guidance for progress checks (when to answer next/continue/refine)
- prompts/tool.md      : when to use the corrective tools, and when to hand back to the policy
- skills/general.md, skills/<task>.md : reusable know-how and stage criteria
- memory/<task>.md     : short lessons learned (what failed, what to avoid)
- policy.json          : knobs, JSON object with only the keys you want to change:
    check_interval (20-200 sim steps between checks; default 100 actual),
    vlm_max_tokens (64-1024), reason (true asks for a short reason in each decision),
    context: {progress, robot_state, previous_image (true/false), history (0-6)},
    recheck_after_tool_steps (1-50), max_consecutive_tools (1-3),
    stall_trigger: {enabled, window_chunks 2-8, min_joint_delta 0-0.5 rad,
                    min_gap_steps 1-200}

Rules:
- Change at most 3 files, and change only what the evidence supports.
- The output JSON format for decisions is added by code; never describe it in the files.
- Prompts and skills are limited to 6000 characters, memory to 4000. Be concise: \
a long prompt dilutes attention and the VLM sees it on every call.
- Only rely on information that is actually shown to the VLM: the images, plus the \
evidence lines enabled through policy.json context.
- Do not mention specific seeds. Write guidance that generalises across scenes.
- Do not repeat an edit that an earlier round already tried and rejected.

Reply with ONLY this JSON:
{"diagnosis": "root causes seen in the evidence",
 "hypothesis": "what the change should improve and why",
 "edits": [{"file": "prompts/check.md", "content": "full new file content"}]}"""


def _parse_reply(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        from vlm_orchestrator.vlm import parse_json

        return parse_json(text)


def call_reflection_model(system: str, text: str, images: list[Path], *, model: str | None,
                          temperature: float, max_tokens: int = 4096) -> str:
    import numpy as np
    import openai
    from PIL import Image

    from vlm_orchestrator.vlm import chat_create, encode_image_b64
    from vlm_orchestrator.vlm.config import resolve_vlm_settings

    settings = resolve_vlm_settings(model=model)
    client = openai.OpenAI(**settings.client_kwargs())
    content: list[dict] = [{"type": "text", "text": text}]
    for path in images:
        content.append({"type": "text", "text": f"Final or key frame from {path.name}:"})
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + encode_image_b64(np.asarray(Image.open(path).convert("RGB")))}})
    response = chat_create(
        client, model=settings.model, temperature=temperature, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
    )
    return response.choices[0].message.content.strip()


# ----------------------------------------------------------------------
# Loop
# ----------------------------------------------------------------------

Evaluator = Callable[[str, Path, Path], Path]
Reflector = Callable[[str, str, list[Path]], str]


class RSILoop:
    def __init__(self, *, experiment_dir: Path, task: str, instruction: str, seeds: list[int],
                 evaluate: Evaluator, reflect: Reflector, max_rounds: int = 5,
                 min_gain: float = 0.05, stop_on_perfect: bool = True,
                 seed_harness: Path | None = None, v0_run_dir: Path | None = None,
                 reflect_only: bool = False, evidence_images: int = 2, log=print):
        self.root = Path(experiment_dir)
        self.task, self.instruction, self.seeds = task, instruction, list(seeds)
        self.evaluate, self.reflect = evaluate, reflect
        self.max_rounds, self.min_gain = max_rounds, min_gain
        self.stop_on_perfect, self.reflect_only = stop_on_perfect, reflect_only
        self.seed_harness, self.v0_run_dir = seed_harness, v0_run_dir
        self.evidence_images, self.log = evidence_images, log
        self.state_path = self.root / "state.json"
        self.state = (json.loads(self.state_path.read_text(encoding="utf-8"))
                      if self.state_path.is_file() else
                      {"task": task, "instruction": instruction, "seeds": self.seeds,
                       "best": None, "rounds": []})

    # -- persistence ----------------------------------------------------
    def _save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)
        (self.root / "best_version.txt").write_text(f"{self.state['best']}\n", encoding="utf-8")
        (self.root / "rsi_report.md").write_text(self.report(), encoding="utf-8")

    def _round(self, version: str) -> dict | None:
        return next((r for r in self.state["rounds"] if r["version"] == version), None)

    def _version_dir(self, version: str) -> Path:
        return self.root / "versions" / version

    def _record(self, entry: dict) -> None:
        self.state["rounds"].append(entry)
        with (self.root / "evolution_log.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
        self._save()

    # -- evaluation -----------------------------------------------------
    def _evaluate(self, version: str) -> tuple[Score, Path | None]:
        eval_dir = self.root / "evals" / version
        eval_dir.mkdir(parents=True, exist_ok=True)
        self.log(f"[rsi] evaluating {version}")
        try:
            run_dir = self.evaluate(version, self._version_dir(version), eval_dir)
        except Exception as exc:  # a failed run must not lose the whole experiment
            self.log(f"[rsi] evaluation of {version} failed: {exc}")
            return Score(problem=f"evaluation failed: {exc}"), None
        score = score_run(run_dir, self.seeds)
        (eval_dir / "result.json").write_text(
            json.dumps({"run_dir": str(run_dir), "score": asdict(score)}, indent=2) + "\n",
            encoding="utf-8")
        return score, run_dir

    # -- reflection -----------------------------------------------------
    def _build_prompt(self, best: dict, last: dict | None) -> tuple[str, list[Path]]:
        best_score = Score(**best["score"])
        text = [f"Task: {self.task}\nInstruction given to the policy: {self.instruction!r}\n"
                f"Seeds are fixed ({len(self.seeds)} scenes). Native step limit applies; "
                "fewer steps is better when success counts tie."]
        digest, images = digest_run(Path(best["run_dir"]), f"{best['version']} (current best)")
        text.append(digest)
        if last is not None and last["status"] in ("rejected", "invalid") and last.get("run_dir"):
            more, extra_images = digest_run(Path(last["run_dir"]),
                                            f"{last['version']} (tried and REJECTED)")
            text.append(more[:DIGEST_CHARS // 2])
            images += extra_images
        history = ["### Rounds so far"]
        for r in self.state["rounds"]:
            s = r["score"]
            history.append(
                f"- {r['version']} (from {r.get('parent') or '-'}): {r['status']}, "
                f"{s['successes']}/{s['episodes']} succeeded, mean steps {s['mean_steps']:.0f}; "
                f"{r.get('reason', '')}. Files: {r.get('files', [])}. "
                f"Hypothesis: {r.get('hypothesis', '-')}")
        text.append("\n".join(history))
        text.append(f"### Current best harness ({best['version']})\n"
                    + read_harness_text(self._version_dir(best["version"])))
        text.append(f"Best so far: {best_score.successes}/{best_score.episodes} successes. "
                    "Propose the next edit.")
        return "\n\n".join(text), images[:self.evidence_images]

    def _next_version(self, best: dict, last: dict | None) -> dict | None:
        version = f"v{len(self.state['rounds'])}"
        prompt, images = self._build_prompt(best, last)
        errors: list[str] = []
        for attempt in range(2):
            extra = ("\n\nYour previous reply could not be applied: " + "; ".join(errors)) if errors else ""
            try:
                reply = _parse_reply(self.reflect(SYSTEM_PROMPT, prompt + extra, images))
            except Exception as exc:
                errors = [f"reply was not valid JSON ({exc})"]
                continue
            child = self._version_dir(version)
            if child.exists():
                shutil.rmtree(child)
            applied, errors = apply_edits(self._version_dir(best["version"]), child,
                                          reply.get("edits"), self.task)
            if applied:
                patch = {"version": version, "parent": best["version"], "files": applied,
                         "diagnosis": reply.get("diagnosis"), "hypothesis": reply.get("hypothesis"),
                         "warnings": errors}
                (child / "patch.json").write_text(json.dumps(patch, indent=2) + "\n", encoding="utf-8")
                (child / "hypothesis.md").write_text(
                    f"# {version}\n\n## Diagnosis\n{reply.get('diagnosis')}\n\n"
                    f"## Hypothesis\n{reply.get('hypothesis')}\n", encoding="utf-8")
                return patch
            shutil.rmtree(child, ignore_errors=True)
        self.log(f"[rsi] reflection produced no applicable edit: {errors}")
        return None

    # -- main loop ------------------------------------------------------
    def run(self) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.state["rounds"]:
            v0 = self._version_dir("v0")
            if not v0.exists():
                if self.seed_harness:
                    shutil.copytree(self.seed_harness, v0)
                else:
                    write_seed(v0)
            if self.v0_run_dir:
                run_dir = Path(self.v0_run_dir)
                score = score_run(run_dir, self.seeds)
            else:
                score, run_dir = self._evaluate("v0")
            if not score.valid or run_dir is None:
                raise RuntimeError(f"baseline evaluation of v0 is unusable: {score.problem}")
            self._record({"version": "v0", "parent": None, "status": "baseline",
                          "score": asdict(score), "run_dir": str(run_dir), "files": []})
            self.state["best"] = "v0"
            self._save()
        while True:
            best = self._round(self.state["best"])
            attempted = len(self.state["rounds"]) - 1
            if attempted >= self.max_rounds:
                self.state["stopped"] = "reached the round limit"
                break
            if self.stop_on_perfect and best["score"]["successes"] == len(self.seeds):
                self.state["stopped"] = "all seeds succeeded"
                break
            last = self.state["rounds"][-1]
            patch = self._next_version(best, last)
            if patch is None:
                self.state["stopped"] = "reflection produced no applicable edit"
                break
            version = patch["version"]
            if self.reflect_only:
                self.state["stopped"] = f"reflect-only: wrote {version} without evaluating"
                break
            score, run_dir = self._evaluate(version)
            better, reason = is_better(score, Score(**best["score"]), self.min_gain)
            status = "accepted" if better else ("invalid" if not score.valid else "rejected")
            self.log(f"[rsi] {version}: {status} - {reason}")
            self._record({"version": version, "parent": best["version"], "status": status,
                          "reason": reason, "score": asdict(score),
                          "run_dir": str(run_dir) if run_dir else None, "files": patch["files"],
                          "hypothesis": patch["hypothesis"]})
            if better:
                self.state["best"] = version
                self._save()
        self._save()
        return self.state

    # -- report ---------------------------------------------------------
    def report(self) -> str:
        lines = [f"# RSI report: {self.task}", "",
                 f"Best version: **{self.state['best']}**"
                 + (f" (stopped: {self.state['stopped']})" if self.state.get("stopped") else ""),
                 "", "| Version | Parent | Status | Success | Mean steps | Success steps | Wall s | VLM tokens | Tool calls | Files | Reason |",
                 "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
        for r in self.state["rounds"]:
            s = r["score"]
            ok = f"{s['mean_success_steps']:.0f}" if s.get("mean_success_steps") else "-"
            lines.append(
                f"| {r['version']} | {r.get('parent') or '-'} | {r['status']} | "
                f"{s['successes']}/{s['episodes']} | {s['mean_steps']:.0f} | {ok} | "
                f"{s['mean_elapsed_s']:.0f} | {s['vlm_tokens']} | {s['tool_calls']} | "
                f"{', '.join(r.get('files', [])) or '-'} | {r.get('reason', '')} |")
        return "\n".join(lines) + "\n"


SequentialEvaluator = Callable[[str, int, Path, Path], Path]


class SequentialRSILoop(RSILoop):
    """Online 1-seed-per-round RSI: 5 rounds across 5 seeds = 5 episodes/task.

    Round 1 runs ``seeds[0]`` with ``v0``.  After each round, reflection edits
    the current best harness to produce an immutable ``v1..v{N-1}`` for the
    next seed.  A version that regresses is marked ``rejected`` so the next
    round branches from the previous best (rollback).
    """

    def __init__(self, *, evaluate_seed: SequentialEvaluator, **kwargs):
        self._evaluate_seed = evaluate_seed
        super().__init__(evaluate=lambda *_: Path(), **kwargs)

    def _evaluate_one(self, version: str, seed: int) -> tuple[Score, Path | None]:
        eval_dir = self.root / "evals" / version
        eval_dir.mkdir(parents=True, exist_ok=True)
        self.log(f"[rsi-seq] evaluating {version} on seed {seed}")
        try:
            run_dir = self._evaluate_seed(version, seed, self._version_dir(version), eval_dir)
        except Exception as exc:
            self.log(f"[rsi-seq] evaluation of {version} (seed {seed}) failed: {exc}")
            return Score(problem=f"evaluation failed: {exc}"), None
        score = score_run(run_dir, [seed])
        (eval_dir / "result.json").write_text(
            json.dumps({"seed": seed, "run_dir": str(run_dir), "score": asdict(score)}, indent=2) + "\n",
            encoding="utf-8")
        return score, run_dir

    def run(self) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        self.state["mode"] = "sequential"
        if not self.state["rounds"]:
            v0 = self._version_dir("v0")
            if not v0.exists():
                if self.seed_harness:
                    shutil.copytree(self.seed_harness, v0)
                else:
                    write_seed(v0)
            seed0 = self.seeds[0]
            score, run_dir = self._evaluate_one("v0", seed0)
            self._record({
                "version": "v0", "parent": None, "seed": seed0,
                "status": "baseline" if score.valid else "invalid",
                "score": asdict(score), "run_dir": str(run_dir) if run_dir else None,
                "files": [],
            })
            self.state["best"] = "v0"
            self._save()

        while len(self.state["rounds"]) < len(self.seeds):
            round_idx = len(self.state["rounds"])
            seed = self.seeds[round_idx]
            version = f"v{round_idx}"
            best = self._round(self.state["best"])
            last = self.state["rounds"][-1]
            # Only reflect when we have at least one valid run_dir as evidence
            source = best if best.get("run_dir") else (last if last.get("run_dir") else None)
            patch = self._next_version(source, last) if source else None
            if patch is None:
                # Keep running remaining seeds with a clean copy of best
                child = self._version_dir(version)
                if child.exists():
                    shutil.rmtree(child)
                shutil.copytree(self._version_dir(best["version"]), child)
                patch = {"version": version, "parent": best["version"], "files": [],
                         "hypothesis": "no edit applied; reused parent"}
            if self.reflect_only:
                self.state["stopped"] = f"reflect-only: wrote {version} without evaluating"
                break
            score, run_dir = self._evaluate_one(version, seed)
            best_score = Score(**best["score"])
            better, reason = is_better(score, best_score, self.min_gain)
            # In sequential mode, if best wasn't valid, any valid run becomes best
            if not best_score.valid and score.valid:
                better, reason = True, "first valid rollout"
            status = "accepted" if better else ("invalid" if not score.valid else "rejected")
            self.log(f"[rsi-seq] {version} (seed {seed}): {status} - {reason}")
            self._record({
                "version": version, "parent": best["version"], "seed": seed,
                "status": status, "reason": reason, "score": asdict(score),
                "run_dir": str(run_dir) if run_dir else None,
                "files": patch["files"], "hypothesis": patch.get("hypothesis"),
            })
            if better:
                self.state["best"] = version
                self._save()
        if not self.state.get("stopped"):
            self.state["stopped"] = "completed all sequential rounds"
        self._save()
        return self.state

    def report(self) -> str:
        rounds = self.state["rounds"]
        total_ok = sum(r["score"]["successes"] for r in rounds)
        total_ep = sum(r["score"]["episodes"] for r in rounds)
        lines = [
            f"# Sequential RSI report: {self.task}", "",
            f"Total: **{total_ok}/{total_ep}** across {len(rounds)} rounds; "
            f"best harness: **{self.state['best']}**"
            + (f" ({self.state['stopped']})" if self.state.get("stopped") else ""),
            "",
            "| Round | Version | Parent | Seed | Status | Success | Steps | Wall s | VLM tokens | Tool calls | Files | Reason |",
            "| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
        for idx, r in enumerate(rounds, 1):
            s = r["score"]
            lines.append(
                f"| {idx} | {r['version']} | {r.get('parent') or '-'} | {r.get('seed', '-')} | "
                f"{r['status']} | {s['successes']}/{s['episodes']} | {s['mean_steps']:.0f} | "
                f"{s['mean_elapsed_s']:.0f} | {s['vlm_tokens']} | {s['tool_calls']} | "
                f"{', '.join(r.get('files', [])) or '-'} | {r.get('reason', '')} |"
            )
        return "\n".join(lines) + "\n"
