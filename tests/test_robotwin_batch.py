# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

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
