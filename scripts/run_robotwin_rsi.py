#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reflection-driven harness improvement on one RoboTwin task (run on gpu13).

Each round launches the existing single-task runner
(``results/robotwin/pre-rsi-suite-setup/run_pace_task_complete.sh``), which starts
the task's π0.5 policy, the VoLo proxy with ``--harness-dir`` and the simulator.
Normal runs without ``ROBOTWIN_HARNESS_DIR`` are unaffected.

Example::

    .venv/bin/python scripts/run_robotwin_rsi.py --task handover_block \\
        --instruction 'Pick up the red block with the left arm, transfer it to the right arm, and place it on the blue pad.' \\
        --seeds 100000 100002 100003 100004 100006
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vlm_orchestrator.rsi import RSILoop, SequentialRSILoop, call_reflection_model  # noqa: E402

RUNNER = ROOT / "results/robotwin/pre-rsi-suite-setup/run_pace_task_complete.sh"


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _available_ram_mib() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        return 10**9
    return 0


def _gpu_free_mib() -> list[tuple[int, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpus = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        idx, free = [int(x.strip()) for x in line.split(",")[:2]]
        gpus.append((idx, free))
    return gpus


def select_gpus(policy_gpu: str, sim_gpu: str, *, policy_min_mib: int = 16384,
                sim_min_mib: int = 6144, ram_min_mib: int = 12288,
                wait_timeout_s: int = 7200) -> tuple[int, int]:
    """Wait for sufficient RAM and GPU headroom, selecting freest GPUs for 'auto'."""
    if policy_gpu != "auto" and sim_gpu != "auto":
        return int(policy_gpu), int(sim_gpu)
    deadline = time.monotonic() + wait_timeout_s
    healthy = 0
    chosen: tuple[int, int] | None = None
    while True:
        ram = _available_ram_mib()
        gpus = _gpu_free_mib()
        by_free = sorted(gpus, key=lambda item: item[1], reverse=True)
        free_map = dict(gpus)
        p_idx = int(policy_gpu) if policy_gpu != "auto" else (by_free[0][0] if by_free else -1)
        p_free = free_map.get(p_idx, 0)
        if sim_gpu != "auto":
            s_idx = int(sim_gpu)
        else:
            others = [g for g in by_free if g[0] != p_idx and g[1] >= sim_min_mib]
            s_idx = others[0][0] if others else p_idx
        s_free = free_map.get(s_idx, 0)
        same_ok = (p_idx != s_idx) or (p_free >= policy_min_mib + sim_min_mib)
        if ram >= ram_min_mib and p_free >= policy_min_mib and s_free >= sim_min_mib and same_ok:
            healthy += 1
            chosen = (p_idx, s_idx)
            if healthy >= 2:
                print(f"[rsi] admitted: ram={ram} MiB, policy_gpu={p_idx} ({p_free} MiB), "
                      f"sim_gpu={s_idx} ({s_free} MiB)", flush=True)
                return chosen
            time.sleep(5)
            continue
        healthy = 0
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"resource admission timed out: ram={ram} MiB (need {ram_min_mib}), "
                f"gpus={gpus}")
        print(f"[rsi] waiting for headroom: ram={ram}/{ram_min_mib} MiB, "
              f"gpus={gpus}", flush=True)
        time.sleep(30)


def _run_seeds(args, seeds: list[int], version_dir: Path, eval_dir: Path) -> Path:
    policy_gpu, sim_gpu = select_gpus(str(args.policy_gpu), str(args.sim_gpu))
    job = eval_dir / "job"
    job.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        VLM_MODEL=args.vlm_model,
        VOLO_SUITE_GIT_SHA=git_sha(),
        VOLO_CHECKPOINT_DIR=str(ROOT / "data/robotwin-pi05-baseline" / args.task),
        VOLO_POLICY_GPU=str(policy_gpu),
        VOLO_SIM_GPU=str(sim_gpu),
        VOLO_ORBAX_RESTORE_GB="6",
        VOLO_POLICY_STARTUP_TIMEOUT_S="1800",
        ROBOTWIN_HARNESS_DIR=str(version_dir),
    )
    if args.tools:
        env["ROBOTWIN_TOOLS"] = "1"
    command = ["bash", str(RUNNER), str(job), args.task,
               args.policy_config or f"pi05_robotwin_{args.task}", args.instruction,
               *map(str, seeds)]
    with (job / "driver.log").open("w") as log:
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    status = (job / "status.txt").read_text().strip() if (job / "status.txt").is_file() else "missing"
    if code != 0 or status != "completed":
        raise RuntimeError(f"runner exit {code}, status {status!r}; see {job / 'driver.log'}")
    return Path((job / "run-directory.txt").read_text().strip())


def make_evaluator(args):
    def evaluate(version: str, version_dir: Path, eval_dir: Path) -> Path:
        return _run_seeds(args, args.seeds, version_dir, eval_dir)

    return evaluate


def make_sequential_evaluator(args):
    def evaluate_seed(version: str, seed: int, version_dir: Path, eval_dir: Path) -> Path:
        return _run_seeds(args, [seed], version_dir, eval_dir)

    return evaluate_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--policy-config", help="default: pi05_robotwin_<task>")
    parser.add_argument("--experiment-dir", type=Path,
                        help="default: results/robotwin/rsi/<UTC timestamp>-<task>; "
                             "an existing directory is resumed")
    parser.add_argument("--max-rounds", type=int, default=5, help="improvement rounds after v0 (default 5)")
    parser.add_argument("--min-gain", type=float, default=0.05,
                        help="relative step/time gain needed to win a success-count tie")
    parser.add_argument("--seed-harness", type=Path, help="harness copied to v0 (default: baseline-equivalent)")
    parser.add_argument("--v0-run-dir", type=Path,
                        help="score an existing run directory as v0 instead of evaluating")
    parser.add_argument("--reflect-only", action="store_true",
                        help="write the next version from the evidence and stop (no simulator)")
    parser.add_argument("--keep-going", action="store_true",
                        help="do not stop early when every seed already succeeds")
    parser.add_argument("--tools", action="store_true", help="enable the RoboTwin tools in every round")
    parser.add_argument("--sequential", action="store_true",
                        help="run 1 seed per round across the given seeds (N rounds total, reflecting after each)")
    parser.add_argument("--evidence-images", type=int, default=2)
    parser.add_argument("--vlm-model", default=os.environ.get("VLM_MODEL", "qwen3-vl-plus"))
    parser.add_argument("--reflection-model", help="default: same as --vlm-model")
    parser.add_argument("--reflection-temperature", type=float, default=0.2)
    parser.add_argument("--policy-gpu", default="auto", help="physical GPU index or 'auto'")
    parser.add_argument("--sim-gpu", default="auto", help="physical GPU index or 'auto'")
    args = parser.parse_args()
    if not 1 <= len(args.seeds) <= 5:
        parser.error("the single-task runner accepts 1-5 seeds")
    if not 0 <= args.max_rounds <= 5:
        parser.error("--max-rounds must be between 0 and 5")

    experiment = args.experiment_dir or (
        ROOT / "results/robotwin/rsi"
        / f"{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}-{args.task}")

    def reflect(system, text, images):
        return call_reflection_model(system, text, images,
                                     model=args.reflection_model or args.vlm_model,
                                     temperature=args.reflection_temperature)

    if args.sequential:
        loop = SequentialRSILoop(
            experiment_dir=experiment, task=args.task, instruction=args.instruction, seeds=args.seeds,
            evaluate_seed=make_sequential_evaluator(args), reflect=reflect,
            max_rounds=len(args.seeds), min_gain=args.min_gain, seed_harness=args.seed_harness,
            reflect_only=args.reflect_only, evidence_images=args.evidence_images,
            log=lambda m: print(m, flush=True))
    else:
        loop = RSILoop(
            experiment_dir=experiment, task=args.task, instruction=args.instruction, seeds=args.seeds,
            evaluate=make_evaluator(args), reflect=reflect, max_rounds=args.max_rounds,
            min_gain=args.min_gain, stop_on_perfect=not args.keep_going, seed_harness=args.seed_harness,
            v0_run_dir=args.v0_run_dir, reflect_only=args.reflect_only,
            evidence_images=args.evidence_images, log=lambda m: print(m, flush=True))
    print(f"[rsi] experiment directory: {experiment}", flush=True)
    state = loop.run()
    print(loop.report())
    print(f"[rsi] best version: {state['best']} ({state.get('stopped')})")


if __name__ == "__main__":
    main()
