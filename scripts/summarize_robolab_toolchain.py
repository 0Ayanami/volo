#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize RoboLab tool_chain evaluation runs into report.json and report.md."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from typing import Any


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def load_episode_results(output_dir: Path, task_name: str | None = None) -> list[dict]:
    """Load RoboLab episode results from .jsonl (v0.3.0) or legacy .json."""
    jsonl_path = output_dir / "episode_results.jsonl"
    json_path = output_dir / "episode_results.json"
    rows: list[dict] = []
    if jsonl_path.is_file():
        rows = read_jsonl(jsonl_path)
    elif json_path.is_file():
        data = read_json(json_path)
        if isinstance(data, list):
            rows = [r for r in data if isinstance(r, dict)]
    if task_name is None:
        return rows
    filtered = [
        row for row in rows
        if row.get("task_name") == task_name or row.get("env_name") == task_name
    ]
    return filtered or rows


def _mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def parse_rewrites_telemetry(rewrites_path: Path) -> dict[str, Any]:
    """Extract tool_chain decision and tool lifecycle metrics from rewrites.jsonl."""
    entries = read_jsonl(rewrites_path)
    subgoal_actions: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    failure_reasons: Counter[str] = Counter()

    for entry in entries:
        etype = entry.get("type")
        if not isinstance(etype, str):
            continue
        event_counts[etype] += 1
        if etype == "tool_chain_step":
            sg_action = entry.get("subgoal_action")
            tool = entry.get("tool")
            if isinstance(sg_action, str):
                subgoal_actions[sg_action] += 1
            if isinstance(tool, str):
                tools[tool] += 1
        elif etype == "grasp_tool_failed":
            reason = str(entry.get("reason") or "grasp_failed").strip()
            failure_reasons[f"grasp:{reason}"] += 1
        elif etype == "place_tool_failed":
            fr = str(entry.get("failure_reason") or "").strip()
            msg = str(entry.get("message") or "").strip()
            detail = fr or msg or "place_failed"
            failure_reasons[f"place:{detail}"] += 1

    return {
        "log_entries": len(entries),
        "tool_chain_steps": event_counts["tool_chain_step"],
        "subgoal_actions": dict(subgoal_actions),
        "tools": dict(tools),
        "grasp_done": event_counts["grasp_tool_done"],
        "grasp_failed": event_counts["grasp_tool_failed"],
        "place_done": event_counts["place_tool_done"],
        "place_failed": event_counts["place_tool_failed"],
        "advances": event_counts["tool_chain_advance"],
        "replans": event_counts["tool_chain_replan"],
        "replan_failed": event_counts["tool_chain_replan_failed"],
        "aborts": event_counts["tool_chain_abort"],
        "task_done_signals": event_counts["tool_chain_done"],
        "episode_caps": event_counts["tool_chain_episode_cap"],
        "vlm_errors": event_counts["tool_chain_vlm_error"],
        "parse_errors": event_counts["tool_chain_parse_error"],
        "failure_reasons": dict(failure_reasons),
    }


def parse_vlm_api_calls(calls_path: Path) -> dict[str, Any]:
    """Aggregate VLM API token and latency stats from vlm_api_calls.jsonl."""
    rows = read_jsonl(calls_path)
    latencies: list[float] = []
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    ok_calls = 0
    error_calls = 0
    for row in rows:
        if row.get("status") == "ok":
            ok_calls += 1
        elif row.get("status") == "error":
            error_calls += 1
        lat = row.get("latency_s")
        if isinstance(lat, (int, float)):
            latencies.append(float(lat))
        if isinstance(row.get("input_tokens"), int):
            input_tokens += row["input_tokens"]
        if isinstance(row.get("output_tokens"), int):
            output_tokens += row["output_tokens"]
        if isinstance(row.get("total_tokens"), int):
            total_tokens += row["total_tokens"]
    return {
        "calls": len(rows),
        "ok_calls": ok_calls,
        "error_calls": error_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "mean_latency_s": _mean_or_none(latencies),
    }


def find_proxy_episode_dirs(orch_dir: Path) -> list[Path]:
    """Find per-episode orchestrator directories under <orch_dir>/<slug>/episode_*."""
    if not orch_dir.is_dir():
        return []
    episodes: list[Path] = []
    for candidate in sorted(orch_dir.glob("*/episode_*")):
        if candidate.is_dir() and (
            (candidate / "rewrites.jsonl").is_file()
            or (candidate / "vlm_api_calls.jsonl").is_file()
            or (candidate / "metadata.json").is_file()
        ):
            episodes.append(candidate)
    return episodes


def _resolve_path(run_dir: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    path = Path(raw_path)
    return path if path.is_absolute() else (run_dir / path)


def summarize_task(run_dir: Path, task_entry: dict) -> dict[str, Any]:
    """Summarize one task entry from manifest.json."""
    task_name = task_entry["task"]
    planned_runs = int(task_entry.get("num_runs", 5))
    robolab_dir = _resolve_path(run_dir, task_entry.get("robolab_output_dir"))
    if robolab_dir is None:
        robolab_dir = run_dir / "robolab_output" / task_name
    orch_dir = _resolve_path(run_dir, task_entry.get("orchestrator_log_dir"))
    if orch_dir is None:
        orch_dir = run_dir / "orchestrator" / task_name

    episodes = load_episode_results(robolab_dir, task_name=task_name)
    scored = len(episodes)
    succeeded = sum(1 for ep in episodes if bool(ep.get("success")))
    scores = [float(ep["score"]) for ep in episodes if isinstance(ep.get("score"), (int, float))]
    durations = [float(ep["duration"]) for ep in episodes if isinstance(ep.get("duration"), (int, float))]
    steps = [int(ep["episode_step"]) for ep in episodes if isinstance(ep.get("episode_step"), int)]

    proxy_dirs = find_proxy_episode_dirs(orch_dir)
    tools_total: Counter[str] = Counter()
    sg_actions_total: Counter[str] = Counter()
    failure_reasons: Counter[str] = Counter()
    grasp_done = 0
    grasp_failed = 0
    place_done = 0
    place_failed = 0
    replans = 0
    aborts = 0
    task_done_signals = 0
    vlm_errors = 0
    parse_errors = 0
    vlm_calls = 0
    vlm_tokens = 0
    vlm_latencies: list[float] = []

    for ep_dir in proxy_dirs:
        telem = parse_rewrites_telemetry(ep_dir / "rewrites.jsonl")
        tools_total.update(telem["tools"])
        sg_actions_total.update(telem["subgoal_actions"])
        failure_reasons.update(telem["failure_reasons"])
        grasp_done += telem["grasp_done"]
        grasp_failed += telem["grasp_failed"]
        place_done += telem["place_done"]
        place_failed += telem["place_failed"]
        replans += telem["replans"]
        aborts += telem["aborts"]
        task_done_signals += telem["task_done_signals"]
        vlm_errors += telem["vlm_errors"]
        parse_errors += telem["parse_errors"]

        vlm = parse_vlm_api_calls(ep_dir / "vlm_api_calls.jsonl")
        vlm_calls += vlm["calls"]
        vlm_tokens += vlm["total_tokens"]
        if vlm["mean_latency_s"] is not None and vlm["calls"] > 0:
            vlm_latencies.extend([vlm["mean_latency_s"]] * vlm["calls"])

    return {
        "id": task_entry.get("id"),
        "task": task_name,
        "category": task_entry.get("category"),
        "status": task_entry.get("status", "pending"),
        "planned_runs": planned_runs,
        "scored": scored,
        "succeeded": succeeded,
        "success_rate": (succeeded / scored) if scored else None,
        "mean_score": _mean_or_none(scores),
        "mean_duration_s": _mean_or_none(durations),
        "mean_steps": _mean_or_none([float(s) for s in steps]),
        "proxy_episodes": len(proxy_dirs),
        "grasp_calls": tools_total["grasp"],
        "place_calls": tools_total["place"],
        "noop_calls": tools_total["noop"],
        "grasp_done": grasp_done,
        "grasp_failed": grasp_failed,
        "place_done": place_done,
        "place_failed": place_failed,
        "replans": replans,
        "aborts": aborts,
        "task_done_signals": task_done_signals,
        "vlm_errors": vlm_errors,
        "parse_errors": parse_errors,
        "vlm_calls": vlm_calls,
        "vlm_tokens": vlm_tokens,
        "mean_vlm_latency_s": _mean_or_none(vlm_latencies),
        "failure_reasons": dict(failure_reasons),
        "episodes": [
            {
                "episode": ep.get("episode"),
                "success": bool(ep.get("success")),
                "score": ep.get("score"),
                "episode_step": ep.get("episode_step"),
                "duration": ep.get("duration"),
                "reason": ep.get("reason"),
            }
            for ep in episodes
        ],
    }


def summarize_suite(run_dir: Path) -> dict[str, Any]:
    """Summarize an entire RoboLab tool_chain run directory."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {run_dir}")
    manifest = read_json(manifest_path)
    task_summaries = [summarize_task(run_dir, entry) for entry in manifest.get("tasks", [])]

    total_planned = sum(t["planned_runs"] for t in task_summaries)
    total_scored = sum(t["scored"] for t in task_summaries)
    total_succeeded = sum(t["succeeded"] for t in task_summaries)
    all_scores = [
        ep["score"]
        for t in task_summaries
        for ep in t["episodes"]
        if isinstance(ep.get("score"), (int, float))
    ]
    all_durations = [
        ep["duration"]
        for t in task_summaries
        for ep in t["episodes"]
        if isinstance(ep.get("duration"), (int, float))
    ]
    total_grasp = sum(t["grasp_calls"] for t in task_summaries)
    total_place = sum(t["place_calls"] for t in task_summaries)
    total_grasp_failed = sum(t["grasp_failed"] for t in task_summaries)
    total_place_failed = sum(t["place_failed"] for t in task_summaries)
    total_vlm_calls = sum(t["vlm_calls"] for t in task_summaries)
    total_vlm_tokens = sum(t["vlm_tokens"] for t in task_summaries)

    failure_breakdown: Counter[str] = Counter()
    for t in task_summaries:
        failure_breakdown.update(t["failure_reasons"])

    return {
        "benchmark": manifest.get("benchmark", "robolab_toolchain"),
        "run_dir": str(run_dir),
        "config": manifest.get("config", {}),
        "overall": {
            "tasks_total": len(task_summaries),
            "tasks_completed": sum(1 for t in task_summaries if t["scored"] >= t["planned_runs"]),
            "planned_episodes": total_planned,
            "scored_episodes": total_scored,
            "succeeded_episodes": total_succeeded,
            "success_rate": (total_succeeded / total_scored) if total_scored else None,
            "mean_score": _mean_or_none([float(s) for s in all_scores]),
            "mean_duration_s": _mean_or_none([float(d) for d in all_durations]),
            "total_grasp_calls": total_grasp,
            "total_place_calls": total_place,
            "total_grasp_failed": total_grasp_failed,
            "total_place_failed": total_place_failed,
            "total_vlm_calls": total_vlm_calls,
            "total_vlm_tokens": total_vlm_tokens,
            "failure_reasons": dict(failure_breakdown),
        },
        "tasks": task_summaries,
    }


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "—"


def _fmt_num(value: float | None, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if value is not None else "—"


def format_markdown(report: dict[str, Any]) -> str:
    """Format a suite report dictionary as Markdown."""
    overall = report["overall"]
    cfg = report.get("config", {})
    lines = [
        f"# RoboLab Tool-Chain Results ({report.get('benchmark', 'robolab_toolchain')})",
        "",
        f"- **Success**: **{overall['succeeded_episodes']} / {overall['scored_episodes']}** "
        f"({_fmt_pct(overall['success_rate'])}; planned {overall['planned_episodes']})",
        f"- **Mean subtask score**: {_fmt_num(overall['mean_score'], 3)}",
        f"- **Mean episode duration**: {_fmt_num(overall['mean_duration_s'], 1)}s",
        f"- **Tool calls**: grasp={overall['total_grasp_calls']} (failed={overall['total_grasp_failed']}), "
        f"place={overall['total_place_calls']} (failed={overall['total_place_failed']})",
        f"- **VLM usage**: {overall['total_vlm_calls']} calls, {overall['total_vlm_tokens']} tokens",
    ]
    if cfg:
        lines.append(
            f"- **Config**: grasp_seg=`{cfg.get('grasp_seg_mode')}`, "
            f"place_seg=`{cfg.get('place_seg_mode')}`, "
            f"motion_planner=`{cfg.get('motion_planner')}`, "
            f"front_cam={cfg.get('use_front_camera')}, "
            f"stack_mode={cfg.get('enable_stack_mode')}"
        )

    lines.extend([
        "",
        "| ID | Task | Cat | Status | Succ / Scored | Plan | Rate | Score | Dur (s) | Grasp (fail) | Place (fail) | VLM tok |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for t in report["tasks"]:
        lines.append(
            f"| {t.get('id') or '—'} | {t['task']} | {t.get('category') or '—'} | {t['status']} | "
            f"{t['succeeded']} / {t['scored']} | {t['planned_runs']} | {_fmt_pct(t['success_rate'])} | "
            f"{_fmt_num(t['mean_score'], 3)} | {_fmt_num(t['mean_duration_s'], 1)} | "
            f"{t['grasp_calls']} ({t['grasp_failed']}) | {t['place_calls']} ({t['place_failed']}) | "
            f"{t['vlm_tokens']} |"
        )

    reasons = overall.get("failure_reasons") or {}
    if reasons:
        lines.extend(["", "## Tool Failure Breakdown", ""])
        for reason, count in sorted(reasons.items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"- `{reason}`: {count}")

    return "\n".join(lines) + "\n"


def write_reports(run_dir: Path) -> dict[str, Any]:
    """Compute summary and persist report.json + report.md inside run_dir."""
    report = summarize_suite(run_dir)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (run_dir / "report.md").write_text(format_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize RoboLab tool_chain evaluation results.")
    parser.add_argument("run_dir", type=Path, help="Run directory containing manifest.json")
    parser.add_argument(
        "--format", choices=["json", "markdown", "both"], default="both",
        help="Output to print (report.json and report.md are always written when --write is set).",
    )
    parser.add_argument("--no-write", action="store_true", help="Do not write report.json/report.md.")
    args = parser.parse_args()

    report = summarize_suite(args.run_dir) if args.no_write else write_reports(args.run_dir)
    if args.format in ("json", "both"):
        print(json.dumps(report, indent=2))
    if args.format in ("markdown", "both"):
        print(format_markdown(report))


if __name__ == "__main__":
    main()
