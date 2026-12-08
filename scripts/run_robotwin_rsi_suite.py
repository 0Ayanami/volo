#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run independent per-task RSI across all 10 RoboTwin benchmark tasks.

Reads task definitions (instructions, seeds, and baseline ``v0`` run directories)
from a completed RoboTwin batch ``report.json``, runs ``scripts/run_robotwin_rsi.py``
independently for each task (skipping tasks already at 100% in ``v0`` or reused
via ``--reuse-task``), and writes a consolidated ``suite_report.md`` /
``suite_report.json`` after every task.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RSI_SCRIPT = ROOT / "scripts/run_robotwin_rsi.py"


def _load_state(task_dir: Path) -> dict | None:
    path = task_dir / "state.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _is_done(state: dict | None, max_rounds: int) -> bool:
    if not state or not state.get("rounds"):
        return False
    if state.get("stopped"):
        return True
    return len(state["rounds"]) - 1 >= max_rounds


def _render_report(suite_dir: Path, tasks: list[dict], *, sequential: bool = False) -> tuple[dict, str]:
    rows = []
    v0_ok = v0_n = best_ok = best_n = 0
    for spec in tasks:
        name = spec["task"]
        state = _load_state(suite_dir / "tasks" / name)
        v0_score = spec["counts"]["succeeded"]
        planned = len(spec["seeds"])
        if not state or not state.get("rounds"):
            rows.append({
                "task": name, "status": "pending", "v0_success": v0_score,
                "best_version": "-", "best_success": 0 if sequential else v0_score, "planned": planned,
                "rounds_run": 0, "v0_mean_steps": None, "best_mean_steps": None,
                "best_tool_calls": 0, "stopped": None,
            })
            continue
        rounds = state["rounds"]
        if sequential or state.get("mode") == "sequential":
            rsi_ok = sum(r["score"]["successes"] for r in rounds)
            rsi_ep = sum(r["score"]["episodes"] for r in rounds)
            steps_list = [r["score"]["mean_steps"] for r in rounds if r["score"]["episodes"] > 0]
            rsi_steps = round(sum(steps_list) / len(steps_list), 1) if steps_list else None
            rsi_tools = sum(r["score"].get("tool_calls", 0) for r in rounds)
            v0_ok += v0_score
            v0_n += planned
            best_ok += rsi_ok
            best_n += rsi_ep
            rows.append({
                "task": name,
                "status": "completed" if state.get("stopped") else "running",
                "v0_success": v0_score,
                "best_version": state["best"],
                "best_success": rsi_ok,
                "planned": planned,
                "rounds_run": len(rounds),
                "v0_mean_steps": None,
                "best_mean_steps": rsi_steps,
                "best_tool_calls": rsi_tools,
                "stopped": state.get("stopped"),
            })
            continue
        v0 = rounds[0]["score"]
        best_r = next(r for r in rounds if r["version"] == state["best"])
        best = best_r["score"]
        v0_ok += v0["successes"]
        v0_n += v0["episodes"]
        best_ok += best["successes"]
        best_n += best["episodes"]
        rows.append({
            "task": name,
            "status": "completed" if state.get("stopped") else "running",
            "v0_success": v0["successes"],
            "best_version": state["best"],
            "best_success": best["successes"],
            "planned": v0["episodes"],
            "rounds_run": len(rounds) - 1,
            "v0_mean_steps": round(v0["mean_steps"], 1),
            "best_mean_steps": round(best["mean_steps"], 1),
            "best_tool_calls": best.get("tool_calls", 0),
            "stopped": state.get("stopped"),
        })

    summary = {
        "updated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "v0_succeeded": v0_ok, "v0_total": v0_n,
        "best_succeeded": best_ok, "best_total": best_n,
        "delta": best_ok - v0_ok,
        "tasks": rows,
    }
    lines = [
        "# RoboTwin 10-Task RSI Suite Report",
        "",
        f"Updated: {summary['updated_at']}",
        "",
        f"- **Baseline (`v0`, subgoal + RoboTwin tools)**: **{v0_ok} / {v0_n}**",
        f"- **RSI Best (`v_best`, subgoal + RoboTwin tools + reflection)**: **{best_ok} / {best_n}** "
        f"(**{best_ok - v0_ok:+d}**)",
        "",
        "| Task | Status | v0 | Best | Best ver | Rounds | v0 steps | Best steps | Best tools | Stopped |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['task']} | {r['status']} | {r['v0_success']}/{r['planned']} | "
            f"{r['best_success']}/{r['planned']} | {r['best_version']} | {r['rounds_run']} | "
            f"{r['v0_mean_steps'] or '-'} | {r['best_mean_steps'] or '-'} | "
            f"{r['best_tool_calls']} | {r['stopped'] or '-'} |"
        )
    return summary, "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, required=True,
                        help="Completed batch report.json providing tasks, seeds, instructions, and v0 run_dir")
    parser.add_argument("--suite-dir", type=Path,
                        help="Output suite directory (existing dir is resumed)")
    parser.add_argument("--tasks", nargs="+", help="Optional subset of task names to run")
    parser.add_argument("--reuse-task", action="append", default=[],
                        help="Reuse an existing single-task RSI dir: TASK=PATH (repeatable)")
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--min-gain", type=float, default=0.05)
    parser.add_argument("--tools", action="store_true", default=True)
    parser.add_argument("--no-tools", dest="tools", action="store_false")
    parser.add_argument("--sequential", action="store_true",
                        help="1 seed per round x 5 rounds per task = 50 total rollouts")
    parser.add_argument("--vlm-model", default=os.environ.get("VLM_MODEL", "qwen3-vl-plus"))
    parser.add_argument("--policy-gpu", default="auto")
    parser.add_argument("--sim-gpu", default="auto")
    args = parser.parse_args()

    baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    tasks = baseline["tasks"]
    if args.tasks:
        wanted = set(args.tasks)
        tasks = [t for t in tasks if t["task"] in wanted]

    suite_dir = args.suite_dir or (
        ROOT / "results/robotwin/rsi"
        / f"{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}-10x5-rsi-tools"
    )
    (suite_dir / "tasks").mkdir(parents=True, exist_ok=True)
    (suite_dir / "baseline-report.txt").write_text(f"{args.baseline_report.resolve()}\n", encoding="utf-8")

    # Link or copy reused completed single-task RSI dirs
    for item in args.reuse_task:
        task_name, src = item.split("=", 1)
        dst = suite_dir / "tasks" / task_name
        if not dst.exists():
            shutil.copytree(Path(src).expanduser().resolve(), dst)

    def flush():
        data, md = _render_report(suite_dir, tasks, sequential=args.sequential)
        (suite_dir / "suite_report.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        (suite_dir / "suite_report.md").write_text(md, encoding="utf-8")

    flush()
    print(f"[rsi-suite] directory: {suite_dir}", flush=True)

    for spec in tasks:
        name = spec["task"]
        task_dir = suite_dir / "tasks" / name
        state = _load_state(task_dir)
        if _is_done(state, args.max_rounds):
            print(f"[rsi-suite] skip {name}: already completed (best={state['best']})", flush=True)
            continue

        print(f"[rsi-suite] === starting {name} (v0={spec['counts']['succeeded']}/{len(spec['seeds'])}) ===",
              flush=True)
        cmd = [
            sys.executable, "-u", str(RSI_SCRIPT),
            "--task", name,
            "--instruction", spec["instruction"],
            "--seeds", *map(str, spec["seeds"]),
            "--policy-config", spec["policy_config"],
            "--experiment-dir", str(task_dir),
            "--max-rounds", str(args.max_rounds),
            "--min-gain", str(args.min_gain),
            "--vlm-model", args.vlm_model,
            "--policy-gpu", str(args.policy_gpu),
            "--sim-gpu", str(args.sim_gpu),
        ]
        if args.sequential:
            cmd.append("--sequential")
        else:
            cmd.extend(["--v0-run-dir", spec["run_dir"]])
        if args.tools:
            cmd.append("--tools")
        task_dir.mkdir(parents=True, exist_ok=True)
        with (task_dir / "rsi.log").open("a", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL).returncode
        print(f"[rsi-suite] finished {name} (exit={code})", flush=True)
        flush()

    print(f"[rsi-suite] all tasks processed. Report: {suite_dir / 'suite_report.md'}", flush=True)


if __name__ == "__main__":
    main()
