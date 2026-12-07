# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize an ordered RoboTwin suite manifest and its task job artifacts."""

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import statistics

if __package__:
    from .summarize_robotwin_eval import latency_stats, read_json, read_jsonl, summarize_run, vlm_stats
else:
    from summarize_robotwin_eval import latency_stats, read_json, read_jsonl, summarize_run, vlm_stats


RUN_PREFIX = "RoboTwin run directory: "
SCORED_TERMINATIONS = {"task_success", "step_budget_exhausted", "task_horizon_exhausted"}


def locate_run(root: Path, job_dir: Path, task: dict) -> Path | None:
    if task.get("run_dir"):
        return root / task["run_dir"]
    pointer = job_dir / "run-directory.txt"
    if pointer.is_file() and (value := pointer.read_text(encoding="utf-8").strip()):
        return job_dir / value
    runner_log = job_dir / "runner.log"
    if runner_log.is_file():
        for line in reversed(runner_log.read_text(encoding="utf-8", errors="replace").splitlines()):
            if line.startswith(RUN_PREFIX) and line[len(RUN_PREFIX):].strip():
                return job_dir / line[len(RUN_PREFIX):].strip()
    if (job_dir / "eval" / "summary.json").is_file():
        return job_dir
    return None


def score_rollouts(seeds: list, episodes: list[dict], status: str) -> tuple[list[dict], list[dict]]:
    unmatched = defaultdict(deque)
    for episode in episodes:
        unmatched[episode["seed"]].append(episode)

    matched = []
    status_fields = status.split()
    job_terminal = bool(status_fields and status_fields[0] in {"completed", "failed"})
    job_phase = next((part.removeprefix("phase=") for part in status_fields if part.startswith("phase=")), None)
    for seed in seeds:
        if not unmatched[seed]:
            matched.append({
                "seed": seed,
                "outcome": "terminal_unrecorded" if job_terminal else "pending",
                "job_failure_phase": job_phase,
            })
            continue

        episode = unmatched[seed].popleft()
        if episode.get("termination") in SCORED_TERMINATIONS:
            outcome = "succeeded" if episode["success"] else "task_failed"
        elif episode.get("error") or episode.get("termination") == "error":
            outcome = "episode_error"
        else:
            outcome = "unscored"
        matched.append({**episode, "outcome": outcome})
    return matched, [episode for remaining in unmatched.values() for episode in remaining]


def rollout_counts(rollouts: list[dict]) -> dict:
    successful = sum(row["outcome"] == "succeeded" for row in rollouts)
    scored = successful + sum(row["outcome"] == "task_failed" for row in rollouts)
    return {
        "planned": len(rollouts),
        "recorded": sum("episode_id" in row for row in rollouts),
        "scored": scored,
        "succeeded": successful,
        "task_failed": scored - successful,
        "episode_errors": sum(row["outcome"] == "episode_error" for row in rollouts),
        "recorded_with_errors": sum(bool(row.get("error")) for row in rollouts),
        "terminal_unrecorded": sum(row["outcome"] == "terminal_unrecorded" for row in rollouts),
        "pending": sum(row["outcome"] == "pending" for row in rollouts),
        "unscored_recorded": sum(row["outcome"] == "unscored" for row in rollouts),
        "completion_rate_scored": successful / scored if scored else None,
        "completion_rate_planned": successful / len(rollouts) if rollouts else None,
    }


def summarize_batch(manifest_path: Path) -> dict:
    manifest = read_json(manifest_path)
    root = manifest_path.resolve().parent
    tasks = []
    all_rollouts = []
    all_inferences = []
    all_times = []
    all_calls = []
    seen_tasks = set()
    seen_runs = set()
    for task in manifest["tasks"]:
        name = task["task"]
        if name in seen_tasks:
            raise ValueError(f"Duplicate task in manifest: {name}")
        seen_tasks.add(name)
        job_dir = root / task["job_dir"]
        status_file = job_dir / "status.txt"
        status = status_file.read_text(encoding="utf-8").strip() if status_file.is_file() else "pending"
        run_dir = locate_run(root, job_dir, task)
        run_report = {}
        raw_episodes = []
        calls = []
        artifact_error = None
        if run_dir is not None:
            run_dir = run_dir.resolve()
            if run_dir in seen_runs:
                raise ValueError(f"Multiple manifest tasks refer to run directory {run_dir}")
            seen_runs.add(run_dir)
            try:
                raw_summary = run_dir / "eval" / "summary.json"
                if raw_summary.is_file():
                    raw_report = read_json(raw_summary)
                    if raw_report["task"] != name or raw_report.get("smoke", False):
                        raise ValueError(f"Expected a policy run for {name} in {raw_summary}")
                    if task.get("task_config") and raw_report["task_config"] != task["task_config"]:
                        raise ValueError(f"Task configuration differs from the manifest in {raw_summary}")
                    if task.get("instruction") and raw_report.get("instruction") != task["instruction"]:
                        raise ValueError(f"Task instruction differs from the manifest in {raw_summary}")
                    run_report = summarize_run(run_dir)
                    raw_episodes = raw_report["episodes"]
                calls = [
                    record
                    for path in sorted((run_dir / "proxy").glob("*/episode_*/vlm_api_calls.jsonl"))
                    for record in read_jsonl(path)
                ]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                artifact_error = f"{type(exc).__name__}: {exc}"

        rollouts, unexpected = score_rollouts(task["seeds"], run_report.get("episodes", []), status)
        inferences = [row for episode in raw_episodes for row in episode.get("inferences", [])]
        all_rollouts.extend(rollouts)
        all_inferences.extend(inferences)
        all_times.extend(raw_episodes)
        all_calls.extend(calls)
        tasks.append({
            **task,
            "status": status,
            "job_dir": str(job_dir),
            "run_dir": str(run_dir) if run_dir is not None else None,
            "git_sha": run_report.get("git_sha"),
            "artifact_error": artifact_error,
            "counts": rollout_counts(rollouts),
            "episode_elapsed": latency_stats(raw_episodes, "elapsed_s"),
            "client_round_trip": latency_stats(inferences, "latency_s"),
            "vla_server_infer": latency_stats(inferences, "vla_server_infer_latency_s"),
            "vlm_usage": vlm_stats(calls),
            "vlm_calls_without_episode_result": run_report.get("vlm_calls_without_episode_result", len(calls)),
            "rollouts": rollouts,
            "unexpected_episodes": unexpected,
        })

    task_rates = [task["counts"]["completion_rate_scored"] for task in tasks if task["counts"]["scored"]]
    return {
        "conditions": {key: val for key, val in manifest.items() if key != "tasks"},
        "counts": rollout_counts(all_rollouts),
        "tasks_with_scored_rollouts": len(task_rates),
        "completion_rate_macro_scored": statistics.mean(task_rates) if task_rates else None,
        "episode_elapsed": latency_stats(all_times, "elapsed_s"),
        "client_round_trip": latency_stats(all_inferences, "latency_s"),
        "vla_server_infer": latency_stats(all_inferences, "vla_server_infer_latency_s"),
        "vlm_usage": vlm_stats(all_calls),
        "vlm_calls_without_episode_result": sum(task["vlm_calls_without_episode_result"] for task in tasks),
        "tasks": tasks,
    }


def render_markdown(report: dict) -> str:
    counts = report["counts"]
    tokens = report["vlm_usage"]
    lines = [
        "# RoboTwin batch results", "",
        f"{counts['succeeded']}/{counts['scored']} scored rollouts succeeded "
        f"across {report['tasks_with_scored_rollouts']} tasks. "
        f"{counts['recorded']} of {counts['planned']} planned rollouts have episode results.",
        "",
        f"Qwen reported {tokens['total_tokens_reported'] if tokens['total_tokens_reported'] is not None else 'unknown'} "
        f"tokens across {tokens['calls']} logged API calls. "
        f"{tokens['calls_without_reported_usage']} calls lack reported usage.", "",
        "| Timing | Samples | Mean (s) | P95 (s) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for title, latency in (
        ("Qwen API", tokens["call_latency"]),
        ("Policy inference", report["vla_server_infer"]),
        ("Client round trip", report["client_round_trip"]),
        ("Episode wall time", report["episode_elapsed"]),
    ):
        mean = "—" if latency["mean_s"] is None else f"{latency['mean_s']:.3f}"
        p95 = "—" if latency["p95_s"] is None else f"{latency['p95_s']:.3f}"
        lines.append(f"| {title} | {latency['count']} | {mean} | {p95} |")
    lines.extend([
        "", "| Task | Succeeded / scored | Planned | Episode errors | Missing after exit | Pending |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for task in report["tasks"]:
        row = task["counts"]
        lines.append(f"| {task['task']} | {row['succeeded']} / {row['scored']} | {row['planned']} | "
                     f"{row['episode_errors']} | {row['terminal_unrecorded']} | {row['pending']} |")
    lines.extend([
        "", "| Task | Seed | Terminal outcome | Actions / budget | Error phase or observed stage | Last reported subgoal |",
        "| --- | ---: | --- | --- | --- | --- |",
    ])
    for task in report["tasks"]:
        for row in task["rollouts"]:
            if row["outcome"] in {"succeeded", "pending"}:
                continue
            phase = (row.get("error") or {}).get("phase") or row.get("job_failure_phase")
            diagnosis = (row.get("task_diagnostics") or {}).get("observed_stage")
            subgoal = (row.get("last_reported_subgoal") or {}).get("instruction") or "—"
            subgoal = " ".join(subgoal.split()).replace("|", "\\|")
            terminal = row.get("termination") or row["outcome"]
            steps = row.get("steps", "—")
            budget = row.get("step_budget")
            lines.append(f"| {task['task']} | {row['seed']} | {terminal} | {steps} / {budget if budget is not None else '—'} | "
                         f"{phase or diagnosis or '—'} | {subgoal} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args()
    report = summarize_batch(args.manifest)
    if args.format == "markdown":
        print(render_markdown(report))
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
