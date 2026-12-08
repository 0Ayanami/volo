# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize episode outcomes, client round trips, and provider-reported VLM usage."""

import argparse
import json
from pathlib import Path
import statistics


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latency_stats(records: list[dict], key: str) -> dict:
    values = [record[key] for record in records if record.get(key) is not None]
    if not values:
        return {"count": 0, "total_s": None, "mean_s": None, "p50_s": None, "p95_s": None}
    p95 = values[0] if len(values) == 1 else statistics.quantiles(values, n=20, method="inclusive")[-1]
    return {
        "count": len(values),
        "total_s": round(sum(values), 6),
        "mean_s": round(statistics.mean(values), 6),
        "p50_s": round(statistics.median(values), 6),
        "p95_s": round(p95, 6),
    }


def known_token_sum(calls: list[dict], key: str) -> int | None:
    reported = [call[key] for call in calls if call.get(key) is not None]
    return sum(reported) if reported else None


def vlm_stats(calls: list[dict]) -> dict:
    return {
        "calls": len(calls),
        "api_errors": sum(call.get("status") == "error" for call in calls),
        "calls_without_reported_usage": sum(call.get("total_tokens") is None for call in calls),
        "models": sorted({call["model"] for call in calls if call.get("model")}),
        "input_tokens_reported": known_token_sum(calls, "input_tokens"),
        "output_tokens_reported": known_token_sum(calls, "output_tokens"),
        "total_tokens_reported": known_token_sum(calls, "total_tokens"),
        "call_latency": latency_stats(calls, "latency_s"),
    }


def summarize_run(run_dir: Path, *, report: dict | None = None) -> dict:
    if report is None:
        report = read_json(run_dir / "eval" / "summary.json")
    proxy_dirs_by_id = {}
    proxy_dirs_by_path = {}
    for path in (run_dir / "proxy").glob("*/episode_*"):
        proxy_dirs_by_path[(path.parent.name, path.name)] = path
        metadata = path / "metadata.json"
        if metadata.is_file() and (client_episode_id := read_json(metadata).get("client_episode_id")):
            proxy_dirs_by_id[client_episode_id] = path

    episodes = []
    all_calls = []
    all_inferences = []
    used_proxy_dirs = set()
    for episode in report["episodes"]:
        proxy_dir = proxy_dirs_by_id.get(episode["episode_id"])
        if proxy_dir is None and (recorded_dir := episode.get("proxy_episode_log_dir")):
            recorded_path = Path(recorded_dir)
            proxy_dir = proxy_dirs_by_path.get((recorded_path.parent.name, recorded_path.name))
        calls = []
        first_vlm_fallback = None
        if proxy_dir is not None:
            used_proxy_dirs.add(proxy_dir)
            calls = read_jsonl(proxy_dir / "vlm_api_calls.jsonl")
            first_vlm_fallback = next(
                (record for record in read_jsonl(proxy_dir / "rewrites.jsonl") if record.get("fallback")),
                None,
            )
        inferences = episode.get("inferences", [])
        all_calls.extend(calls)
        all_inferences.extend(inferences)
        last_subgoal = next(
            (
                {"step": row["step"], "index": row["subgoal_index"], "instruction": row["instruction"]}
                for row in reversed(inferences) if row.get("subgoal_index") is not None
            ),
            None,
        )
        first_orchestrator_failure = next(
            ({"step": row["step"], "diagnosis": row["failure"]} for row in inferences if row.get("failure")),
            None,
        )
        episodes.append({
            "episode_id": episode["episode_id"],
            "seed": episode["seed"],
            "success": episode["success"],
            "steps": episode["steps"],
            "step_budget": episode.get("step_budget"),
            "termination": episode.get("termination"),
            "error": episode.get("error"),
            "episode_elapsed_s": episode.get("elapsed_s"),
            "last_reported_subgoal": last_subgoal,
            "first_orchestrator_failure": first_orchestrator_failure,
            "first_vlm_fallback": first_vlm_fallback,
            "task_diagnostics": episode.get("task_diagnostics"),
            "task_diagnostics_error": episode.get("task_diagnostics_error"),
            "policy_observations": episode.get("policy_observations"),
            "robotwin_tool_calls": [row["robotwin_tool"] for row in inferences if "robotwin_tool" in row],
            "client_round_trip": latency_stats(inferences, "latency_s"),
            "vla_server_infer": latency_stats(inferences, "vla_server_infer_latency_s"),
            "vlm_usage": vlm_stats(calls),
        })

    unassigned_calls = [
        call
        for proxy_dir in sorted(set(proxy_dirs_by_path.values()) - used_proxy_dirs)
        for call in read_jsonl(proxy_dir / "vlm_api_calls.jsonl")
    ]
    all_calls.extend(unassigned_calls)
    requested = report.get("num_episodes_requested")
    successful = sum(episode["success"] for episode in episodes)
    scored = sum(
        episode["termination"] in {"task_success", "step_budget_exhausted", "task_horizon_exhausted"}
        for episode in episodes
    )
    sha_path = run_dir / "git-sha.txt"
    return {
        "task": report["task"],
        "task_config": report["task_config"],
        "instruction": report.get("instruction"),
        "git_sha": sha_path.read_text(encoding="utf-8").strip() if sha_path.is_file() else None,
        "configured_seeds": report.get("seeds"),
        "step_unit": report.get("step_unit"),
        "robotwin_tools": report.get("robotwin_tools", False),
        "episodes_requested": requested,
        "episodes_recorded": len(episodes),
        "episodes_scored": scored,
        "episodes_succeeded": successful,
        "episodes_with_errors": sum(episode["error"] is not None for episode in episodes),
        "completion_rate": successful / scored if scored else None,
        "completion_rate_requested": successful / requested if requested else None,
        "episode_elapsed": latency_stats(episodes, "episode_elapsed_s"),
        "client_round_trip": latency_stats(all_inferences, "latency_s"),
        "vla_server_infer": latency_stats(all_inferences, "vla_server_infer_latency_s"),
        "vlm_usage": vlm_stats(all_calls),
        "vlm_calls_without_episode_result": len(unassigned_calls),
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Run produced by scripts/run_robotwin_eval.sh")
    args = parser.parse_args()
    print(json.dumps(summarize_run(args.run_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
