# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoboLab tool_chain 10x5 runner and summarizer."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.run_robolab_toolchain import (
    DEFAULT_TASK_SPEC,
    GpuAdmissionError,
    build_grasp_server_cmd,
    build_orchestrator_cmd,
    build_parser,
    build_robolab_eval_cmd,
    load_task_spec,
    parse_nvidia_smi_csv,
    run_suite,
    select_gpus,
)
from scripts.summarize_robolab_toolchain import format_markdown, summarize_suite, write_reports


def test_task_spec_has_10_unique_tasks():
    spec = load_task_spec(DEFAULT_TASK_SPEC)
    assert len(spec["tasks"]) == 10
    names = [t["task"] for t in spec["tasks"]]
    assert len(set(names)) == 10
    for item in spec["tasks"]:
        assert item["id"]
        assert item["category"]
        assert item["instruction"]
        assert item["episode_length_s"] > 0
        assert item["num_runs"] == 5
        assert item["task_dirs"] == ["robovolo"]


def test_task_spec_filter_and_override():
    spec = load_task_spec(
        DEFAULT_TASK_SPEC,
        task_filter=["InferClearTableTask", "SwapBowlFruitsTask"],
        num_runs_override=2,
    )
    assert [t["task"] for t in spec["tasks"]] == ["InferClearTableTask", "SwapBowlFruitsTask"]
    assert all(t["num_runs"] == 2 for t in spec["tasks"])

    with pytest.raises(ValueError, match="not found"):
        load_task_spec(DEFAULT_TASK_SPEC, task_filter=["NonExistentTask"])


def test_command_builders():
    args = build_parser().parse_args([
        "--grasp-seg-mode", "gdino_sam2",
        "--place-seg-mode", "vlm_point",
        "--motion-planner", "linear",
        "--vlm-model", "qwen3-vl-plus",
    ])
    args.robolab_python = args.robolab_dir / ".venv" / "bin" / "python"

    grasp_cmd = build_grasp_server_cmd(args, 18003)
    assert "--enable-sam2" in grasp_cmd
    assert "--enable-gdino" in grasp_cmd
    assert "--enable-sam3" not in grasp_cmd
    assert "--enable-curobo" not in grasp_cmd
    assert "18003" in grasp_cmd

    orch_cmd = build_orchestrator_cmd(
        args,
        orch_port=18001,
        log_dir=Path("/tmp/orch"),
        robolab_output_dir=Path("/tmp/rl_out"),
    )
    assert "--mode" in orch_cmd and "tool_chain" in orch_cmd
    assert "--grasp-seg-mode" in orch_cmd and "gdino_sam2" in orch_cmd
    assert "--place-seg-mode" in orch_cmd and "vlm_point" in orch_cmd
    assert "--use-front-camera" in orch_cmd
    assert "--enable-stack-mode" in orch_cmd
    assert "--vlm-model" in orch_cmd and "qwen3-vl-plus" in orch_cmd

    eval_cmd = build_robolab_eval_cmd(
        args,
        task="InferClearTableTask",
        task_dirs=["robovolo"],
        num_runs=5,
        orch_port=18001,
        output_folder_name="robolab_toolchain/run1/InferClearTableTask",
    )
    assert "--headless" in eval_cmd
    assert "--remote-port" in eval_cmd and "18001" in eval_cmd
    assert "--task-dirs" in eval_cmd and "robovolo" in eval_cmd
    assert "--num-runs" in eval_cmd and "5" in eval_cmd
    assert "--enable-gt-state" in eval_cmd


def test_gpu_admission_logic():
    csv = "\n".join([
        "0, 5000, 85651, 95",
        "1, 20000, 85651, 10",
        "2, 12000, 85651, 20",
        "3, 4000, 85651, 99",
    ])
    gpus = parse_nvidia_smi_csv(csv)
    assert len(gpus) == 4
    g_idx, s_idx = select_gpus(gpus, min_grasp_vram_gb=10.0, min_sim_vram_gb=16.0)
    assert s_idx == 1
    assert g_idx == 2

    # Single GPU fallback when only one card has enough combined VRAM
    single_csv = "0, 32768, 85651, 0\n1, 2048, 85651, 90\n"
    g2, s2 = select_gpus(parse_nvidia_smi_csv(single_csv), min_grasp_vram_gb=10.0, min_sim_vram_gb=16.0)
    assert (g2, s2) == (0, 0)

    # Insufficient VRAM raises GpuAdmissionError
    busy_csv = "0, 4096, 85651, 98\n1, 7000, 85651, 95\n"
    with pytest.raises(GpuAdmissionError):
        select_gpus(parse_nvidia_smi_csv(busy_csv), min_grasp_vram_gb=10.0, min_sim_vram_gb=16.0)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_summarize_suite_and_markdown(tmp_path: Path):
    run_dir = tmp_path / "suite"
    rl_out = run_dir / "robolab_output" / "InferClearTableTask"
    _write_jsonl(
        rl_out / "episode_results.jsonl",
        [
            {"task_name": "InferClearTableTask", "episode": 0, "success": True, "score": 1.0, "episode_step": 120, "duration": 24.0, "reason": "done"},
            {"task_name": "InferClearTableTask", "episode": 1, "success": False, "score": 0.5, "episode_step": 200, "duration": 40.0, "reason": "timeout"},
        ],
    )
    ep0 = run_dir / "orchestrator" / "InferClearTableTask" / "clear_table" / "episode_0"
    _write_jsonl(
        ep0 / "rewrites.jsonl",
        [
            {"type": "tool_chain_step", "subgoal_action": "continue", "tool": "grasp"},
            {"type": "grasp_tool_done"},
            {"type": "tool_chain_step", "subgoal_action": "continue", "tool": "place"},
            {"type": "place_tool_failed", "failure_reason": "perception_no_target", "message": "not found"},
            {"type": "tool_chain_step", "subgoal_action": "advance", "tool": "noop"},
            {"type": "tool_chain_done"},
        ],
    )
    _write_jsonl(
        ep0 / "vlm_api_calls.jsonl",
        [
            {"status": "ok", "latency_s": 1.5, "input_tokens": 100, "output_tokens": 30, "total_tokens": 130},
            {"status": "ok", "latency_s": 2.5, "input_tokens": 120, "output_tokens": 40, "total_tokens": 160},
        ],
    )

    manifest = {
        "benchmark": "robolab_robovolo_toolchain_10x5",
        "config": {"grasp_seg_mode": "gdino_sam2", "place_seg_mode": "vlm_point", "motion_planner": "linear"},
        "tasks": [
            {
                "id": "L57",
                "task": "InferClearTableTask",
                "category": "CI",
                "num_runs": 2,
                "status": "completed",
                "robolab_output_dir": "robolab_output/InferClearTableTask",
                "orchestrator_log_dir": "orchestrator/InferClearTableTask",
            }
        ],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    report = write_reports(run_dir)
    assert report["overall"]["scored_episodes"] == 2
    assert report["overall"]["succeeded_episodes"] == 1
    assert report["overall"]["success_rate"] == pytest.approx(0.5)
    assert report["overall"]["mean_score"] == pytest.approx(0.75)
    assert report["overall"]["total_grasp_calls"] == 1
    assert report["overall"]["total_place_calls"] == 1
    assert report["overall"]["total_place_failed"] == 1
    assert report["overall"]["total_vlm_tokens"] == 290
    assert report["overall"]["failure_reasons"] == {"place:perception_no_target": 1}

    md = format_markdown(summarize_suite(run_dir))
    assert "InferClearTableTask" in md
    assert "1 / 2" in md
    assert "place:perception_no_target" in md


def test_resume_skips_completed_tasks(tmp_path: Path):
    run_dir = tmp_path / "resume_suite"
    robolab_dir = tmp_path / "RoboLab"
    rel_out = f"robolab_toolchain/{run_dir.name}/RecoverFallenFruitTask"
    _write_jsonl(
        robolab_dir / "output" / rel_out / "episode_results.jsonl",
        [
            {"task_name": "RecoverFallenFruitTask", "episode": i, "success": True, "score": 1.0, "duration": 10.0}
            for i in range(5)
        ],
    )
    spec = load_task_spec(DEFAULT_TASK_SPEC, task_filter=["RecoverFallenFruitTask"])
    args = build_parser().parse_args([
        "--robolab-dir", str(robolab_dir),
        "--output-dir", str(run_dir),
        "--resume",
    ])
    args.robolab_python = robolab_dir / ".venv" / "bin" / "python"

    class _FakeProc:
        returncode = 0

        def poll(self):
            return None

        def send_signal(self, _sig):
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.returncode = -9

    with (
        patch("scripts.run_robolab_toolchain.query_gpus", return_value=[
            {"index": 0, "free_mib": 40000.0, "total_mib": 85651.0, "util_pct": 0.0},
            {"index": 1, "free_mib": 40000.0, "total_mib": 85651.0, "util_pct": 0.0},
        ]),
        patch("scripts.run_robolab_toolchain.subprocess.Popen", return_value=_FakeProc()) as popen_mock,
        patch("scripts.run_robolab_toolchain._wait_for_http_health"),
        patch("scripts.run_robolab_toolchain.subprocess.run") as run_mock,
    ):
        rc = run_suite(args, spec)

    assert rc == 0
    # Only grasp_server started; eval client & orchestrator skipped for completed task.
    assert popen_mock.call_count == 1
    assert run_mock.call_count == 0
    saved = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert saved["tasks"][0]["status"] == "completed"
