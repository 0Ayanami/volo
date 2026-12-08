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
SCORED_OUTCOMES = {"succeeded", "task_failed"}
TERMINAL_STATUSES = {"completed", "failed"}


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
    job_terminal = bool(status_fields and status_fields[0] in TERMINAL_STATUSES)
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
        "active": sum(row["outcome"] == "pending" and row.get("attempt_active", False) for row in rollouts),
        "unscored_recorded": sum(row["outcome"] == "unscored" for row in rollouts),
        "remaining_unscored": len(rollouts) - scored,
        "completion_rate_scored": successful / scored if scored else None,
        "completion_rate_planned": successful / len(rollouts) if rollouts else None,
    }


def read_proxy_calls(run_dir: Path) -> tuple[dict, dict, dict]:
    rows_by_dir = {}
    dirs_by_episode = defaultdict(list)
    episode_by_dir = {}
    for directory in sorted((run_dir / "proxy").glob("*/episode_*")):
        if not directory.is_dir():
            continue
        rows = read_jsonl(directory / "vlm_api_calls.jsonl")
        rows_by_dir[directory] = rows
        metadata_path = directory / "metadata.json"
        metadata = read_json(metadata_path) if metadata_path.is_file() else {}
        markers = {row["client_episode_id"] for row in rows if row.get("client_episode_id")}
        if metadata.get("client_episode_id"):
            markers.add(metadata["client_episode_id"])
        if len(markers) == 1:
            marker = next(iter(markers))
            dirs_by_episode[marker].append(directory)
            episode_by_dir[directory] = marker
        elif markers:
            episode_by_dir[directory] = None
    return rows_by_dir, dirs_by_episode, episode_by_dir


def match_proxy_dir(attempt: dict, episode: dict) -> Path | None:
    # Client episode IDs are reusable across attempts, so keep this search scoped to one run.
    directories = attempt["proxy_dirs_by_episode"].get(episode["episode_id"], [])
    pointer = episode.get("proxy_episode_log_dir")
    if pointer:
        path = Path(pointer)
        inside_run = attempt["run_path"] / "proxy" / path.parent.name / path.name
        marker = attempt["proxy_episode_by_dir"].get(inside_run, episode["episode_id"])
        if inside_run in attempt["calls_by_dir"] and marker == episode["episode_id"]:
            return inside_run
    return directories[0] if len(directories) == 1 else None


def read_attempt(root: Path, task: dict, spec: dict, index: int, seen_runs: dict) -> dict:
    name = task["task"]
    seeds = spec.get("seeds", task["seeds"])
    if any(seed not in task["seeds"] for seed in seeds):
        raise ValueError(f"Attempt {index} for {name} requests a seed outside the task plan")
    job_dir = root / spec["job_dir"]
    status_file = job_dir / "status.txt"
    status = status_file.read_text(encoding="utf-8").strip() if status_file.is_file() else "pending"
    status_fields = status.split()
    state = status_fields[0] if status_fields else "pending"
    run_dir = locate_run(root, job_dir, spec)
    attempt = {
        "index": index,
        "seeds": seeds,
        "job_dir": str(job_dir),
        "status": status,
        "active": state not in TERMINAL_STATUSES | {"pending"},
        "run_path": None,
        "git_sha": None,
        "artifact_error": None,
        "raw_episodes": {},
        "calls_by_dir": {},
        "proxy_dirs_by_episode": {},
        "proxy_episode_by_dir": {},
        "vlm_calls_without_episode_result": 0,
    }
    run_report = {}
    if run_dir is not None:
        run_dir = run_dir.resolve()
        attempt["run_path"] = run_dir
        previous_task = seen_runs.setdefault(run_dir, name)
        if previous_task != name:
            raise ValueError(f"Multiple manifest tasks refer to run directory {run_dir}")
        try:
            sha_path = run_dir / "git-sha.txt"
            if sha_path.is_file():
                attempt["git_sha"] = sha_path.read_text(encoding="utf-8").strip()
            raw_summary = run_dir / "eval" / "summary.json"
            if raw_summary.is_file():
                raw_report = read_json(raw_summary)
                if raw_report["task"] != name or raw_report.get("smoke", False):
                    raise ValueError(f"Expected a policy run for {name} in {raw_summary}")
                for field in ("task_config", "instruction"):
                    if task.get(field) and raw_report.get(field) != task[field]:
                        raise ValueError(f"Task {field} differs from the manifest in {raw_summary}")
                if "robotwin_tools" in task and raw_report.get("robotwin_tools", False) != task["robotwin_tools"]:
                    raise ValueError(f"RoboTwin tool mode differs from the manifest in {raw_summary}")
                attempt["raw_episodes"] = {row["episode_id"]: row for row in raw_report["episodes"]}
                run_report = summarize_run(run_dir, report=raw_report)
            (attempt["calls_by_dir"], attempt["proxy_dirs_by_episode"],
             attempt["proxy_episode_by_dir"]) = read_proxy_calls(run_dir)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            attempt["artifact_error"] = f"{type(exc).__name__}: {exc}"
            # Client summaries are written atomically. A separate telemetry error can leave
            # an otherwise valid episode score and software failure step available.
            run_report.setdefault("episodes", list(attempt["raw_episodes"].values()))

    attempt["vlm_calls_without_episode_result"] = run_report.get(
        "vlm_calls_without_episode_result", sum(map(len, attempt["calls_by_dir"].values()))
    )
    attempt["rollouts"], attempt["unexpected_episodes"] = score_rollouts(
        seeds, run_report.get("episodes", []), status
    )
    return attempt


def select_rollouts(seeds: list, attempts: list[dict]) -> tuple[list[dict], list[tuple[dict, dict]], int]:
    candidates = defaultdict(list)
    for attempt in attempts:
        for row in attempt["rollouts"]:
            candidates[row["seed"]].append((attempt, row))

    rollouts = []
    scored_rows = []
    duplicate_scored = 0
    for seed in seeds:
        entries = candidates[seed]
        scored = [(attempt, row) for attempt, row in entries if row["outcome"] in SCORED_OUTCOMES]
        if scored:
            selected_attempt, row = scored[0]
            scored_rows.append((selected_attempt, row))
            duplicate_scored += len(scored) - 1
        elif entries:
            selected_attempt, row = entries[-1]
        else:
            rollouts.append({"seed": seed, "outcome": "pending", "job_failure_phase": None})
            continue
        rollouts.append({
            **row,
            "attempt_index": selected_attempt["index"],
            "attempt_active": selected_attempt["active"],
            "attempt_run_dir": str(selected_attempt["run_path"]) if selected_attempt["run_path"] else None,
            "attempt_git_sha": selected_attempt["git_sha"],
        })
    return rollouts, scored_rows, duplicate_scored


def metric_summary(episodes, calls) -> dict:
    inferences = [row for episode in episodes for row in episode.get("inferences", [])]
    return {
        "episode_elapsed": latency_stats(episodes, "elapsed_s"),
        "client_round_trip": latency_stats(inferences, "latency_s"),
        "vla_server_infer": latency_stats(inferences, "vla_server_infer_latency_s"),
        "vlm_usage": vlm_stats(calls),
    }


def summarize_task(root: Path, task: dict, seen_runs: dict, use_selected_metrics: bool):
    task_has_attempts = "attempts" in task
    specs = task["attempts"] if task_has_attempts else [task]
    if task_has_attempts and len(set(task["seeds"])) != len(task["seeds"]):
        raise ValueError(f"Multi-attempt task {task['task']} requires unique planned seeds")
    if task_has_attempts:
        for spec in specs:
            seeds = spec.get("seeds", task["seeds"])
            if len(set(seeds)) != len(seeds):
                raise ValueError(f"Multi-attempt task {task['task']} repeats a seed in one attempt")
    attempts = [read_attempt(root, task, spec, index, seen_runs) for index, spec in enumerate(specs, 1)]
    if task_has_attempts:
        rollouts, scored_rows, duplicate_scored = select_rollouts(task["seeds"], attempts)
    else:
        attempt = attempts[0]
        rollouts = [{**row, "attempt_active": attempt["active"]} for row in attempt["rollouts"]]
        scored_rows = [(attempt, row) for row in rollouts if row["outcome"] in SCORED_OUTCOMES]
        duplicate_scored = 0

    operational_episodes = {}
    operational_calls = {}
    selected_episodes = []
    selected_calls = {}
    baseline_rows = {(row.get("attempt_index", 1), row["episode_id"]): row
                     for row in rollouts if row["outcome"] in SCORED_OUTCOMES}
    for attempt in attempts:
        for episode_id, episode in attempt["raw_episodes"].items():
            operational_episodes[(attempt["run_path"], episode_id)] = episode
        operational_calls.update({directory.resolve(): calls for directory, calls in attempt["calls_by_dir"].items()})
    for attempt, row in scored_rows:
        episode = attempt["raw_episodes"].get(row["episode_id"])
        if episode is None:
            continue
        selected_episodes.append(episode)
        proxy_dir = match_proxy_dir(attempt, episode)
        episode_calls = []
        if proxy_dir is not None:
            episode_calls = attempt["calls_by_dir"][proxy_dir]
            selected_calls[proxy_dir.resolve()] = episode_calls
        if use_selected_metrics:
            selected = baseline_rows[(attempt["index"], row["episode_id"])]
            selected["vlm_usage"] = vlm_stats(episode_calls)
            selected["proxy_episode_log_dir"] = str(proxy_dir) if proxy_dir is not None else None
            selected["first_vlm_fallback"] = None
            if proxy_dir is not None:
                try:
                    selected["first_vlm_fallback"] = next(
                        (record for record in read_jsonl(proxy_dir / "rewrites.jsonl") if record.get("fallback")),
                        None,
                    )
                except (OSError, ValueError) as exc:
                    selected["proxy_evidence_error"] = f"{type(exc).__name__}: {exc}"

    def flatten(by_directory):
        return [call for calls in by_directory.values() for call in calls]

    all_episodes = list(operational_episodes.values())
    all_calls = flatten(operational_calls)
    baseline_calls = flatten(selected_calls)
    episodes = selected_episodes if use_selected_metrics else all_episodes
    calls = baseline_calls if use_selected_metrics else all_calls
    latest = attempts[-1] if attempts else {}
    audits = [{
        "index": attempt["index"],
        "seeds": attempt["seeds"],
        "job_dir": attempt["job_dir"],
        "run_dir": str(attempt["run_path"]) if attempt["run_path"] is not None else None,
        "status": attempt["status"],
        "active": attempt["active"],
        "git_sha": attempt["git_sha"],
        "artifact_error": attempt["artifact_error"],
        "counts": rollout_counts(attempt["rollouts"]),
        "rollouts": attempt["rollouts"],
    } for attempt in attempts]
    result = {
        **task,
        "status": latest.get("status", "pending"),
        "job_dir": latest.get("job_dir"),
        "run_dir": str(latest["run_path"]) if latest.get("run_path") is not None else None,
        "git_sha": latest.get("git_sha"),
        "artifact_error": latest.get("artifact_error"),
        "counts": rollout_counts(rollouts),
        **metric_summary(episodes, calls),
        "operational_metrics": metric_summary(all_episodes, all_calls),
        "vlm_calls_outside_scored_results": len(all_calls) - len(baseline_calls),
        "vlm_calls_without_episode_result": sum(
            attempt["vlm_calls_without_episode_result"]
            for attempt in {attempt["run_path"]: attempt for attempt in attempts}.values()
        ),
        "duplicate_scored_results": duplicate_scored,
        "rollouts": rollouts,
        "attempt_diagnostics": audits,
        "unexpected_episodes": [row for attempt in attempts for row in attempt["unexpected_episodes"]],
    }
    return result, episodes, calls, all_episodes, all_calls


def summarize_batch(manifest_path: Path) -> dict:
    manifest = read_json(manifest_path)
    root = manifest_path.resolve().parent
    tasks = []
    all_episodes = []
    all_calls = []
    operational_episodes = []
    operational_calls = []
    seen_tasks = set()
    seen_runs = {}
    use_selected_metrics = any("attempts" in task for task in manifest["tasks"])
    for task in manifest["tasks"]:
        name = task["task"]
        if name in seen_tasks:
            raise ValueError(f"Duplicate task in manifest: {name}")
        seen_tasks.add(name)
        result, episodes, calls, attempted_episodes, attempted_calls = summarize_task(
            root, task, seen_runs, use_selected_metrics
        )
        tasks.append(result)
        all_episodes.extend(episodes)
        all_calls.extend(calls)
        operational_episodes.extend(attempted_episodes)
        operational_calls.extend(attempted_calls)

    all_rollouts = [row for task in tasks for row in task["rollouts"]]
    task_rates = [task["counts"]["completion_rate_scored"] for task in tasks if task["counts"]["scored"]]
    return {
        "conditions": {key: val for key, val in manifest.items() if key != "tasks"},
        "counts": rollout_counts(all_rollouts),
        "tasks_with_scored_rollouts": len(task_rates),
        "completion_rate_macro_scored": statistics.mean(task_rates) if task_rates else None,
        "metric_scope": "selected_scored_rollouts" if use_selected_metrics else "recorded_attempts",
        **metric_summary(all_episodes, all_calls),
        "operational_metrics": metric_summary(operational_episodes, operational_calls),
        "vlm_calls_outside_scored_results": sum(task["vlm_calls_outside_scored_results"] for task in tasks),
        "vlm_calls_without_episode_result": sum(task["vlm_calls_without_episode_result"] for task in tasks),
        "duplicate_scored_results": sum(task["duplicate_scored_results"] for task in tasks),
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
        f"{counts['remaining_unscored']} rollouts remain unscored, including {counts['active']} in active attempts.",
        "",
        f"Qwen reported {tokens['total_tokens_reported'] if tokens['total_tokens_reported'] is not None else 'unknown'} "
        f"tokens across {tokens['calls']} logged API calls. "
        f"{tokens['calls_without_reported_usage']} calls lack reported usage.",
    ]
    if report["metric_scope"] == "selected_scored_rollouts":
        lines.extend([
            "", "Baseline timing and token totals use the selected scored episodes.",
            f"{report['vlm_calls_outside_scored_results']} other API calls are captured in operational metrics.",
        ])
    lines.extend(["", "| Timing | Samples | Mean (s) | P95 (s) |", "| --- | ---: | ---: | ---: |"])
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
