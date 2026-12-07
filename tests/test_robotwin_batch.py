# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from scripts.summarize_robotwin_batch import render_markdown, summarize_batch


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def episode(task, seed, *, success, latency):
    return {
        "episode_id": f"{task}_{seed}",
        "seed": seed,
        "success": success,
        "steps": 20,
        "step_budget": 20,
        "termination": "task_success" if success else "task_horizon_exhausted",
        "elapsed_s": latency + 1,
        "inferences": [{"step": 15, "subgoal_index": 1, "instruction": "Put down the object",
                        "latency_s": latency, "vla_server_infer_latency_s": latency / 2}],
    }


def test_batch_uses_planned_denominators_and_pools_latency_samples(tmp_path):
    first, failed, active = (tmp_path / name for name in ("first", "failed", "active"))
    for job in (first, failed, active):
        job.mkdir()
    first_run = tmp_path / "runs" / "first"
    active_run = tmp_path / "runs" / "active"
    (first / "status.txt").write_text("failed phase=runner exit_code=1\n", encoding="utf-8")
    (failed / "status.txt").write_text("failed phase=warming_action_policy exit_code=1\n", encoding="utf-8")
    (active / "status.txt").write_text("evaluating\n", encoding="utf-8")
    (first / "run-directory.txt").write_text(str(first_run), encoding="utf-8")
    (active / "runner.log").write_text(f"RoboTwin run directory: {active_run}\n", encoding="utf-8")
    write_json(first_run / "eval" / "summary.json", {
        "task": "place_bottle", "task_config": "demo_clean", "instruction": "Place the bottle.",
        "episodes": [episode("place_bottle", 10, success=True, latency=1),
                     episode("place_bottle", 11, success=False, latency=2)],
    })
    write_json(active_run / "eval" / "summary.json", {
        "task": "stack_blocks", "task_config": "demo_clean", "instruction": "Stack the blocks.",
        "episodes": [episode("stack_blocks", 13, success=True, latency=100)],
    })
    for run, task, seed, records in (
        (first_run, "place_bottle", 10, [{"status": "ok", "total_tokens": 30, "latency_s": .2}]),
        (active_run, "stack_blocks", 13, [
            {"status": "ok", "total_tokens": 50, "latency_s": .4},
            {"status": "error", "total_tokens": None, "latency_s": .6},
        ]),
    ):
        directory = run / "proxy" / task / "episode_1"
        write_json(directory / "metadata.json", {"client_episode_id": f"{task}_{seed}"})
        (directory / "vlm_api_calls.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {
        "mode": "subgoal", "tasks": [
            {"task": "place_bottle", "job_dir": "first", "seeds": [10, 11, 15]},
            {"task": "open_laptop", "job_dir": "failed", "seeds": [12]},
            {"task": "stack_blocks", "job_dir": "active", "seeds": [13, 14]},
        ],
    })

    report = summarize_batch(manifest)

    assert report["conditions"] == {"mode": "subgoal"}
    assert report["counts"]["planned"] == 6
    assert report["counts"]["scored"] == 3
    assert report["counts"]["terminal_unrecorded"] == 2
    assert report["counts"]["pending"] == 1
    assert report["counts"]["completion_rate_scored"] == pytest.approx(2 / 3)
    assert report["counts"]["completion_rate_planned"] == pytest.approx(2 / 6)
    assert report["completion_rate_macro_scored"] == pytest.approx(.75)
    assert report["client_round_trip"]["p95_s"] == pytest.approx(90.2)
    assert report["vla_server_infer"]["count"] == 3
    assert report["vlm_usage"]["calls"] == 3
    assert report["vlm_usage"]["calls_without_reported_usage"] == 1
    assert report["vlm_usage"]["total_tokens_reported"] == 80
    markdown = render_markdown(report)
    assert "warming_action_policy" in markdown
    assert "Put down the object" in markdown


def test_resume_keeps_first_score_and_joins_usage_within_the_selected_attempt(tmp_path):
    task = "place_bottle"
    first_job = tmp_path / "first"
    retry_job = tmp_path / "retry"
    stopped_job = tmp_path / "stopped"
    first_run = tmp_path / "runs" / "first"
    retry_run = tmp_path / "runs" / "retry"
    for job, status in (
        (first_job, "failed phase=runner exit_code=1"),
        (retry_job, "evaluating"),
        (stopped_job, "failed phase=policy_startup exit_code=124"),
    ):
        job.mkdir()
        (job / "status.txt").write_text(status + "\n", encoding="utf-8")
    for job, run in ((first_job, first_run), (retry_job, retry_run)):
        (job / "run-directory.txt").write_text(str(run), encoding="utf-8")

    def record_proxy_call(run, index, seed, tokens, *, write_metadata=True):
        directory = run / "proxy" / task / f"episode_{index}"
        directory.mkdir(parents=True)
        marker = f"{task}_{seed}"
        if write_metadata:
            write_json(directory / "metadata.json", {"client_episode_id": marker})
        (directory / "vlm_api_calls.jsonl").write_text(json.dumps({
            "client_episode_id": marker, "status": "ok", "total_tokens": tokens, "latency_s": 1,
        }) + "\n", encoding="utf-8")
        return str(directory)

    record_proxy_call(first_run, 1, 10, 10)
    record_proxy_call(first_run, 2, 11, 5)
    retry_duplicate_log = record_proxy_call(retry_run, 1, 10, 100)
    retry_selected_log = record_proxy_call(retry_run, 2, 11, 20, write_metadata=False)
    for directory, fallback in ((retry_duplicate_log, "wrong"), (retry_selected_log, "selected")):
        write_json(Path(directory) / "rewrites.jsonl", {"fallback": fallback})
    record_proxy_call(retry_run, 3, 900, 7)

    first_error = episode(task, 11, success=False, latency=3)
    first_error.update(termination="error", error={"phase": "policy_inference", "step": 0})
    retry_success = episode(task, 11, success=True, latency=2)
    retry_success["proxy_episode_log_dir"] = retry_duplicate_log
    for run, rows in (
        (first_run, [episode(task, 10, success=False, latency=1), first_error]),
        (retry_run, [episode(task, 10, success=True, latency=100), retry_success]),
    ):
        write_json(run / "eval" / "summary.json", {"task": task, "task_config": "demo_clean", "episodes": rows})
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"tasks": [{"task": task, "seeds": [10, 11, 12, 13], "attempts": [
        {"job_dir": first_job.name, "seeds": [10, 11]},
        {"job_dir": retry_job.name, "seeds": [10, 11, 12]},
        {"job_dir": stopped_job.name, "seeds": [13]},
    ]}]})

    report = summarize_batch(manifest)

    assert report["counts"]["scored"] == 2
    assert report["counts"]["succeeded"] == 1
    assert report["counts"]["remaining_unscored"] == 2
    assert report["counts"]["active"] == 1
    assert report["counts"]["terminal_unrecorded"] == 1
    assert report["duplicate_scored_results"] == 1
    assert report["metric_scope"] == "selected_scored_rollouts"
    assert report["vlm_usage"]["total_tokens_reported"] == 30
    assert report["vlm_calls_outside_scored_results"] == 3
    assert report["operational_metrics"]["vlm_usage"]["total_tokens_reported"] == 142
    assert report["client_round_trip"]["count"] == 2
    assert report["client_round_trip"]["p95_s"] == pytest.approx(1.95)
    assert report["operational_metrics"]["client_round_trip"]["count"] == 4
    first, second, third, fourth = report["tasks"][0]["rollouts"]
    assert (first["attempt_index"], first["outcome"]) == (1, "task_failed")
    assert (second["attempt_index"], second["outcome"]) == (2, "succeeded")
    assert second["vlm_usage"]["total_tokens_reported"] == 20
    assert second["proxy_episode_log_dir"].endswith("episode_2")
    assert second["first_vlm_fallback"]["fallback"] == "selected"
    assert (third["attempt_index"], third["outcome"]) == (2, "pending")
    assert (fourth["attempt_index"], fourth["outcome"]) == (3, "terminal_unrecorded")
    assert fourth["job_failure_phase"] == "policy_startup"
