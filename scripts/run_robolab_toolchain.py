#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch and manage RoboLab tool_chain multi-task baseline evaluations on gpu13."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

if __package__:
    from .summarize_robolab_toolchain import load_episode_results, write_reports
else:
    from summarize_robolab_toolchain import load_episode_results, write_reports


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK_SPEC = REPO_ROOT / "scripts" / "robolab_toolchain_tasks_10.json"
DEFAULT_ROBOLAB_DIR = Path("/home/zuozhigang/RoboLab")
DEFAULT_VOLO_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
DEFAULT_GRASPGEN_PYTHON = REPO_ROOT / "data" / "graspgen-venv" / "bin" / "python"
DEFAULT_GRIPPER_CONFIG = (
    REPO_ROOT / "data" / "GraspGen" / "models" / "checkpoints" / "graspgen_franka_panda.yml"
)
DEFAULT_HF_HOME = REPO_ROOT / "data" / "hf-cache"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"


class GpuAdmissionError(RuntimeError):
    """Raised when available GPU memory does not satisfy admission thresholds."""


def allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def load_task_spec(spec_path: Path, *, task_filter: list[str] | None = None, num_runs_override: int | None = None) -> dict[str, Any]:
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError(f"Task spec {spec_path} has no tasks")

    default_runs = int(data.get("default_num_runs", 5))
    default_dirs = list(data.get("task_dirs") or ["robovolo"])
    filter_set = set(task_filter) if task_filter else None

    tasks: list[dict[str, Any]] = []
    for item in raw_tasks:
        name = item["task"]
        if filter_set is not None and name not in filter_set:
            continue
        tasks.append({
            "id": item.get("id"),
            "task": name,
            "category": item.get("category"),
            "category_name": item.get("category_name"),
            "episode_length_s": item.get("episode_length_s"),
            "instruction": item.get("instruction"),
            "task_dirs": list(item.get("task_dirs") or default_dirs),
            "num_runs": int(num_runs_override if num_runs_override is not None else item.get("num_runs", default_runs)),
            "status": "pending",
        })

    if filter_set is not None:
        found = {t["task"] for t in tasks}
        missing = sorted(filter_set - found)
        if missing:
            raise ValueError(f"Requested task(s) not found in {spec_path}: {missing}")
    return {
        "benchmark": data.get("benchmark", "robolab_toolchain"),
        "description": data.get("description", ""),
        "tasks": tasks,
    }


def parse_nvidia_smi_csv(csv_text: str) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        gpus.append({
            "index": int(parts[0]),
            "free_mib": float(parts[1]),
            "total_mib": float(parts[2]),
            "util_pct": float(parts[3]),
        })
    return gpus


def query_gpus() -> list[dict[str, Any]]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return parse_nvidia_smi_csv(proc.stdout)


def select_gpus(
    gpus: list[dict[str, Any]],
    *,
    grasp_gpu: str = "auto",
    sim_gpu: str = "auto",
    min_grasp_vram_gb: float = 10.0,
    min_sim_vram_gb: float = 16.0,
) -> tuple[int, int]:
    """Select (grasp_gpu, sim_gpu) respecting free VRAM thresholds."""
    by_idx = {g["index"]: g for g in gpus}
    min_grasp_mib = min_grasp_vram_gb * 1024.0
    min_sim_mib = min_sim_vram_gb * 1024.0

    def _check_explicit(raw: str, required_mib: float, label: str) -> int:
        idx = int(raw)
        if idx not in by_idx:
            raise GpuAdmissionError(f"Requested {label} GPU {idx} not found (available: {sorted(by_idx)})")
        free = by_idx[idx]["free_mib"]
        if free < required_mib:
            raise GpuAdmissionError(
                f"{label} GPU {idx} has {free / 1024:.1f} GiB free (< {required_mib / 1024:.1f} GiB required)"
            )
        return idx

    if grasp_gpu != "auto" and sim_gpu != "auto":
        g_idx = int(grasp_gpu)
        s_idx = int(sim_gpu)
        if g_idx == s_idx:
            _check_explicit(grasp_gpu, min_grasp_mib + min_sim_mib, "shared grasp+sim")
        else:
            _check_explicit(grasp_gpu, min_grasp_mib, "grasp")
            _check_explicit(sim_gpu, min_sim_mib, "sim")
        return g_idx, s_idx

    ranked = sorted(gpus, key=lambda g: g["free_mib"], reverse=True)
    if sim_gpu != "auto":
        s_idx = _check_explicit(sim_gpu, min_sim_mib, "sim")
    else:
        sim_cands = [g for g in ranked if g["free_mib"] >= min_sim_mib]
        if not sim_cands:
            summary = ", ".join(f"gpu{g['index']}={g['free_mib']/1024:.1f}G" for g in gpus)
            raise GpuAdmissionError(f"No GPU has >= {min_sim_vram_gb:.1f} GiB free for RoboLab sim ({summary})")
        s_idx = sim_cands[0]["index"]

    if grasp_gpu != "auto":
        req = (min_grasp_mib + min_sim_mib) if int(grasp_gpu) == s_idx else min_grasp_mib
        g_idx = _check_explicit(grasp_gpu, req, "grasp")
    else:
        distinct = [g for g in ranked if g["index"] != s_idx and g["free_mib"] >= min_grasp_mib]
        if distinct:
            g_idx = distinct[0]["index"]
        elif by_idx[s_idx]["free_mib"] >= (min_grasp_mib + min_sim_mib):
            g_idx = s_idx
        else:
            summary = ", ".join(f"gpu{g['index']}={g['free_mib']/1024:.1f}G" for g in gpus)
            raise GpuAdmissionError(
                f"No GPU has >= {min_grasp_vram_gb:.1f} GiB free for grasp server alongside sim gpu{s_idx} ({summary})"
            )

    return g_idx, s_idx


def build_grasp_server_cmd(args: argparse.Namespace, port: int) -> list[str]:
    cmd = [
        str(args.graspgen_python),
        "-u",
        "-m",
        "vlm_orchestrator.grasp.server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gripper-config",
        str(args.gripper_config),
    ]
    seg_modes = {args.grasp_seg_mode, args.place_seg_mode}
    if seg_modes & {"gdino_sam2", "molmo_sam2", "vlm_sam2"}:
        cmd.append("--enable-sam2")
    if "gdino_sam2" in seg_modes:
        cmd.append("--enable-gdino")
    if "sam3" in seg_modes:
        cmd.append("--enable-sam3")
    if args.motion_planner == "curobo":
        cmd.append("--enable-curobo")
    cmd.append("--verbose")
    return cmd


def build_orchestrator_cmd(
    args: argparse.Namespace,
    *,
    orch_port: int,
    log_dir: Path,
    robolab_output_dir: Path,
) -> list[str]:
    cmd = [
        str(args.volo_python),
        "-u",
        "-m",
        "vlm_orchestrator.cli",
        "--host",
        "127.0.0.1",
        "--port",
        str(orch_port),
        "--env",
        "robolab",
        "--mode",
        "tool_chain",
        "--grasp-seg-mode",
        args.grasp_seg_mode,
        "--place-seg-mode",
        args.place_seg_mode,
        "--motion-planner",
        args.motion_planner,
        "--grasp-topdown-threshold",
        str(args.grasp_topdown_threshold),
        "--tool-chain-max-tools-per-subgoal",
        str(args.max_tools_per_subgoal),
        "--tool-chain-max-tools-per-episode",
        str(args.max_tools_per_episode),
        "--enable-stack-mode" if args.enable_stack_mode else "--no-enable-stack-mode",
        "--robolab-output-dir",
        str(robolab_output_dir),
        "--log-dir",
        str(log_dir),
        "--verbose",
    ]
    if args.use_front_camera:
        cmd.append("--use-front-camera")
    if args.vlm_model:
        cmd.extend(["--vlm-model", args.vlm_model])
    return cmd


def build_robolab_eval_cmd(
    args: argparse.Namespace,
    *,
    task: str,
    task_dirs: list[str],
    num_runs: int,
    orch_port: int,
    output_folder_name: str,
) -> list[str]:
    return [
        str(args.robolab_python),
        "-u",
        str(args.robolab_dir / "policies" / "volo" / "run.py"),
        "--headless",
        "--policy",
        "pi05",
        "--open-loop-horizon",
        "8",
        "--remote-host",
        "127.0.0.1",
        "--remote-port",
        str(orch_port),
        "--task-dirs",
        *task_dirs,
        "--task",
        task,
        "--num-runs",
        str(num_runs),
        "--enable-subtask",
        "--enable-gt-state",
        "--video-mode",
        args.video_mode,
        "--output-folder-name",
        output_folder_name,
    ]


def _task_class_exists(robolab_dir: Path, task_dirs: list[str], task_name: str) -> bool:
    needle = f"class {task_name}"
    for sub in task_dirs:
        folder = robolab_dir / "robolab" / "tasks" / sub
        if not folder.is_dir():
            continue
        for py_file in folder.glob("*.py"):
            if needle in py_file.read_text(encoding="utf-8", errors="replace"):
                return True
    return False


def check_environment(args: argparse.Namespace, spec: dict[str, Any]) -> int:
    """Verify CPU-side installations, weights, VLM config, tasks, and report GPU VRAM."""
    failures: list[str] = []

    def _ok(msg: str) -> None:
        print(f"[OK]   {msg}")

    def _fail(msg: str) -> None:
        print(f"[FAIL] {msg}")
        failures.append(msg)

    # 1. Binaries & paths
    for label, path in (
        ("volo python", args.volo_python),
        ("graspgen python", args.graspgen_python),
        ("robolab python", args.robolab_python),
        ("robolab dir", args.robolab_dir),
        ("gripper config", args.gripper_config),
    ):
        if Path(path).exists():
            _ok(f"{label}: {path}")
        else:
            _fail(f"Missing {label}: {path}")

    # 2. VLM config resolution in volo_python
    if Path(args.volo_python).exists():
        vlm_code = (
            "from vlm_orchestrator.vlm.config import resolve_vlm_settings; "
            "s=resolve_vlm_settings(); "
            "assert s.base_url and s.api_key, f'missing VLM config: {s}'; "
            "print(s.model, s.base_url)"
        )
        proc = subprocess.run(
            [str(args.volo_python), "-c", vlm_code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            _ok(f"VLM config: {proc.stdout.strip()}")
        else:
            _fail(f"VLM config check failed: {proc.stderr.strip() or proc.stdout.strip()}")

    # 3. GraspGen + perception imports & checkpoint resolution
    if Path(args.graspgen_python).exists():
        gg_code = (
            "import torch, pointnet2_ops, spconv.pytorch, torch_scatter, transformers, fastapi; "
            "from sam2.sam2_image_predictor import SAM2ImagePredictor; "
            "from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg; "
            "import vlm_orchestrator.grasp.server; "
            f"cfg=load_grasp_cfg({str(args.gripper_config)!r}); "
            "print(torch.__version__, 'cuda=', torch.version.cuda)"
        )
        gg_env = {
            **os.environ,
            "HF_HOME": str(args.hf_home),
            "HF_ENDPOINT": args.hf_endpoint,
            "HF_HUB_DISABLE_XET": "1",
        }
        proc = subprocess.run(
            [str(args.graspgen_python), "-c", gg_code],
            env=gg_env,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            _ok(f"graspgen-venv imports + cfg: {proc.stdout.strip()}")
        else:
            _fail(f"graspgen-venv check failed: {proc.stderr.strip() or proc.stdout.strip()}")

    # 4. RoboLab imports (CPU-only with OMNI_KIT_ACCEPT_EULA=Y)
    if Path(args.robolab_python).exists():
        rl_code = (
            "import torch, isaacsim, isaaclab, robolab; "
            "from robolab.tasks import robovolo; "
            "print(torch.__version__, 'robolab=', robolab.__file__)"
        )
        rl_env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "Y"}
        proc = subprocess.run(
            [str(args.robolab_python), "-c", rl_code],
            env=rl_env,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            _ok(f"RoboLab imports: {proc.stdout.strip()}")
        else:
            _fail(f"RoboLab import check failed: {proc.stderr.strip() or proc.stdout.strip()}")

    # 5. Tasks present in RoboLab
    missing_tasks = [
        t["task"]
        for t in spec["tasks"]
        if not _task_class_exists(args.robolab_dir, t["task_dirs"], t["task"])
    ]
    if not missing_tasks:
        _ok(f"All {len(spec['tasks'])} tasks found in {args.robolab_dir}/robolab/tasks")
    else:
        _fail(f"Missing tasks in RoboLab: {missing_tasks}")

    # 6. GPU VRAM advisory
    try:
        gpus = query_gpus()
        vram_str = ", ".join(f"gpu{g['index']}={g['free_mib']/1024:.1f}/{g['total_mib']/1024:.1f}GiB" for g in gpus)
        try:
            g_idx, s_idx = select_gpus(
                gpus,
                grasp_gpu=args.grasp_gpu,
                sim_gpu=args.sim_gpu,
                min_grasp_vram_gb=args.min_grasp_vram_gb,
                min_sim_vram_gb=args.min_sim_vram_gb,
            )
            _ok(f"GPU admission ready (grasp=gpu{g_idx}, sim=gpu{s_idx}; {vram_str})")
        except GpuAdmissionError as exc:
            print(f"[INFO] GPU currently busy ({exc}) — install checks unaffected")
    except Exception as exc:
        print(f"[INFO] Could not query nvidia-smi: {exc}")

    return 1 if failures else 0


def _wait_for_http_health(port: int, proc: subprocess.Popen, timeout_s: float = 300.0) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Grasp server exited early with code {proc.returncode}")
        try:
            with urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (URLError, OSError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Grasp server did not become healthy on :{port} within {timeout_s}s")


def _wait_for_tcp_port(port: int, proc: subprocess.Popen, label: str, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{label} exited early with code {proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"{label} did not open :{port} within {timeout_s}s")


def _stop_process(proc: subprocess.Popen | None, *, sig: int = signal.SIGTERM, timeout_s: float = 15.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(sig)
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def _save_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _ensure_symlink(link_path: Path, target_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_symlink() and link_path.resolve() == target_path.resolve():
            return
        if link_path.is_symlink() or link_path.is_file():
            link_path.unlink()
        else:
            shutil.rmtree(link_path)
    link_path.symlink_to(target_path, target_is_directory=True)


def run_suite(args: argparse.Namespace, spec: dict[str, Any]) -> int:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "results" / "robolab_toolchain" / f"{ts}-10x5")
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = run_dir / "manifest.json"
    if args.resume and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "benchmark": spec["benchmark"],
            "description": spec["description"],
            "created_at": ts,
            "config": {
                "grasp_seg_mode": args.grasp_seg_mode,
                "place_seg_mode": args.place_seg_mode,
                "motion_planner": args.motion_planner,
                "grasp_topdown_threshold": args.grasp_topdown_threshold,
                "enable_stack_mode": args.enable_stack_mode,
                "use_front_camera": args.use_front_camera,
                "vlm_model": args.vlm_model,
                "max_tools_per_subgoal": args.max_tools_per_subgoal,
                "max_tools_per_episode": args.max_tools_per_episode,
                "video_mode": args.video_mode,
            },
            "tasks": spec["tasks"],
        }
        _save_manifest(run_dir, manifest)

    grasp_port = args.grasp_port or allocate_free_port()
    orch_port = args.orch_port or allocate_free_port()
    if orch_port == grasp_port:
        orch_port = allocate_free_port()

    if args.dry_run:
        print(f"Run dir: {run_dir}")
        print("Grasp server:", " ".join(build_grasp_server_cmd(args, grasp_port)))
        for item in manifest["tasks"]:
            tname = item["task"]
            rel_out = f"robolab_toolchain/{run_dir.name}/{tname}"
            rl_task_dir = args.robolab_dir / "output" / rel_out
            orch_dir = run_dir / "orchestrator" / tname
            print(f"\n[{tname}]")
            print("  Orch:", " ".join(build_orchestrator_cmd(args, orch_port=orch_port, log_dir=orch_dir, robolab_output_dir=rl_task_dir)))
            print("  Eval:", " ".join(build_robolab_eval_cmd(args, task=tname, task_dirs=item["task_dirs"], num_runs=int(item["num_runs"]), orch_port=orch_port, output_folder_name=rel_out)))
        return 0

    while True:
        try:
            gpus = query_gpus()
            grasp_gpu, sim_gpu = select_gpus(
                gpus,
                grasp_gpu=args.grasp_gpu,
                sim_gpu=args.sim_gpu,
                min_grasp_vram_gb=args.min_grasp_vram_gb,
                min_sim_vram_gb=args.min_sim_vram_gb,
            )
            break
        except GpuAdmissionError as exc:
            if args.wait_for_gpu and args.wait_for_gpu > 0:
                print(f"[WAIT] {exc}; retrying in {args.wait_for_gpu}s...")
                time.sleep(args.wait_for_gpu)
            else:
                print(f"[ERROR] {exc}", file=sys.stderr)
                return 2

    manifest["gpus"] = {"grasp_gpu": grasp_gpu, "sim_gpu": sim_gpu}
    _save_manifest(run_dir, manifest)

    services_dir = run_dir / "_services"
    services_dir.mkdir(parents=True, exist_ok=True)
    grasp_log_file = (services_dir / "grasp_server.log").open("a", encoding="utf-8")

    grasp_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(grasp_gpu),
        "HF_HOME": str(args.hf_home),
        "HF_ENDPOINT": args.hf_endpoint,
        "HF_HUB_DISABLE_XET": "1",
        "NO_PROXY": _with_loopback(os.environ.get("NO_PROXY", "")),
        "no_proxy": _with_loopback(os.environ.get("no_proxy", "")),
    }
    grasp_cmd = build_grasp_server_cmd(args, grasp_port)
    grasp_proc: subprocess.Popen | None = None
    orch_proc: subprocess.Popen | None = None

    def _cleanup(*_args) -> None:
        _stop_process(orch_proc, sig=signal.SIGINT, timeout_s=10.0)
        _stop_process(grasp_proc, sig=signal.SIGTERM, timeout_s=10.0)

    old_int = signal.signal(signal.SIGINT, lambda *a: (_cleanup(), sys.exit(130)))
    old_term = signal.signal(signal.SIGTERM, lambda *a: (_cleanup(), sys.exit(143)))

    try:
        print(f"[START] Grasp server on gpu{grasp_gpu} :{grasp_port} (log: {services_dir / 'grasp_server.log'})")
        grasp_proc = subprocess.Popen(
            grasp_cmd,
            cwd=str(REPO_ROOT),
            env=grasp_env,
            stdout=grasp_log_file,
            stderr=subprocess.STDOUT,
        )
        _wait_for_http_health(grasp_port, grasp_proc, timeout_s=300.0)
        print(f"[READY] Grasp server healthy on :{grasp_port}")

        for item in manifest["tasks"]:
            tname = item["task"]
            num_runs = int(item["num_runs"])
            rel_out = f"robolab_toolchain/{run_dir.name}/{tname}"
            rl_task_dir = args.robolab_dir / "output" / rel_out
            orch_dir = run_dir / "orchestrator" / tname
            item["robolab_output_dir"] = str(Path("robolab_output") / tname)
            item["orchestrator_log_dir"] = str(Path("orchestrator") / tname)

            if args.resume:
                existing = load_episode_results(rl_task_dir, task_name=tname)
                if len(existing) >= num_runs:
                    print(f"[SKIP] {tname}: already has {len(existing)}/{num_runs} scored episodes")
                    item["status"] = "completed"
                    _ensure_symlink(run_dir / "robolab_output" / tname, rl_task_dir)
                    _save_manifest(run_dir, manifest)
                    write_reports(run_dir)
                    continue

            item["status"] = "running"
            _save_manifest(run_dir, manifest)
            orch_dir.mkdir(parents=True, exist_ok=True)
            orch_log_file = (orch_dir / "orchestrator.log").open("a", encoding="utf-8")

            orch_env = {
                **os.environ,
                "GRASP_SERVER_HOST": "127.0.0.1",
                "GRASP_SERVER_PORT": str(grasp_port),
                "NO_PROXY": _with_loopback(os.environ.get("NO_PROXY", "")),
                "no_proxy": _with_loopback(os.environ.get("no_proxy", "")),
            }
            orch_cmd = build_orchestrator_cmd(
                args,
                orch_port=orch_port,
                log_dir=orch_dir,
                robolab_output_dir=rl_task_dir,
            )
            print(f"[TASK] {tname}: starting orchestrator on :{orch_port}")
            orch_proc = subprocess.Popen(
                orch_cmd,
                cwd=str(REPO_ROOT),
                env=orch_env,
                stdout=orch_log_file,
                stderr=subprocess.STDOUT,
            )
            try:
                _wait_for_tcp_port(orch_port, orch_proc, "orchestrator", timeout_s=90.0)
                sim_env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": str(sim_gpu),
                    "OMNI_KIT_ACCEPT_EULA": "Y",
                    "NO_PROXY": _with_loopback(os.environ.get("NO_PROXY", "")),
                    "no_proxy": _with_loopback(os.environ.get("no_proxy", "")),
                }
                eval_cmd = build_robolab_eval_cmd(
                    args,
                    task=tname,
                    task_dirs=item["task_dirs"],
                    num_runs=num_runs,
                    orch_port=orch_port,
                    output_folder_name=rel_out,
                )
                print(f"[TASK] {tname}: running {num_runs} episode(s) on gpu{sim_gpu}")
                with (orch_dir / "eval.log").open("a", encoding="utf-8") as eval_log:
                    rc = subprocess.run(
                        eval_cmd,
                        cwd=str(args.robolab_dir),
                        env=sim_env,
                        stdout=eval_log,
                        stderr=subprocess.STDOUT,
                    ).returncode
                if rl_task_dir.is_dir():
                    _ensure_symlink(run_dir / "robolab_output" / tname, rl_task_dir)
                item["eval_returncode"] = rc
                scored = len(load_episode_results(rl_task_dir, task_name=tname))
                item["status"] = "completed" if rc == 0 and scored >= num_runs else "failed"
                print(f"[DONE] {tname}: rc={rc}, scored={scored}/{num_runs}")
            finally:
                _stop_process(orch_proc, sig=signal.SIGINT, timeout_s=15.0)
                orch_proc = None
                orch_log_file.close()
                _save_manifest(run_dir, manifest)
                write_reports(run_dir)
    finally:
        _cleanup()
        grasp_log_file.close()
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)

    report = write_reports(run_dir)
    overall = report["overall"]
    print(
        f"\nSuite finished: {overall['succeeded_episodes']}/{overall['scored_episodes']} succeeded "
        f"(report: {run_dir / 'report.md'})"
    )
    return 0 if overall["tasks_completed"] == overall["tasks_total"] else 1


def _with_loopback(existing: str) -> str:
    items = [item.strip() for item in existing.split(",") if item.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in items:
            items.append(host)
    return ",".join(items)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RoboLab tool_chain 10x5 baseline suite.")
    parser.add_argument("--task-spec", type=Path, default=DEFAULT_TASK_SPEC)
    parser.add_argument("--tasks", nargs="+", default=None, help="Optional task subset from --task-spec")
    parser.add_argument("--num-runs", type=int, default=None, help="Override repetitions per task")
    parser.add_argument("--output-dir", default=None, help="Suite output directory under results/robolab_toolchain/")
    parser.add_argument("--resume", action="store_true", help="Skip tasks already having >= num-runs scored episodes")

    parser.add_argument("--robolab-dir", type=Path, default=DEFAULT_ROBOLAB_DIR)
    parser.add_argument("--robolab-python", type=Path, default=None, help="Default: <robolab-dir>/.venv/bin/python")
    parser.add_argument("--volo-python", type=Path, default=DEFAULT_VOLO_PYTHON)
    parser.add_argument("--graspgen-python", type=Path, default=DEFAULT_GRASPGEN_PYTHON)
    parser.add_argument("--gripper-config", type=Path, default=DEFAULT_GRIPPER_CONFIG)
    parser.add_argument("--hf-home", type=Path, default=DEFAULT_HF_HOME)
    parser.add_argument("--hf-endpoint", default=DEFAULT_HF_ENDPOINT)

    parser.add_argument(
        "--grasp-seg-mode",
        choices=["gdino_sam2", "sam3", "molmo_sam2", "vlm_sam2", "gt_sim"],
        default="gdino_sam2",
    )
    parser.add_argument(
        "--place-seg-mode",
        choices=["vlm_point", "molmo_point", "sam3", "gdino_sam2", "gt_sim"],
        default="vlm_point",
    )
    parser.add_argument("--motion-planner", choices=["linear", "curobo"], default="linear")
    parser.add_argument("--grasp-topdown-threshold", type=float, default=0.85)
    parser.add_argument("--enable-stack-mode", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-front-camera", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vlm-model", default=None)
    parser.add_argument("--max-tools-per-subgoal", type=int, default=5)
    parser.add_argument("--max-tools-per-episode", type=int, default=30)
    parser.add_argument("--video-mode", choices=["all", "none", "success", "failure"], default="all")

    parser.add_argument("--grasp-gpu", default="auto")
    parser.add_argument("--sim-gpu", default="auto")
    parser.add_argument("--min-grasp-vram-gb", type=float, default=10.0)
    parser.add_argument("--min-sim-vram-gb", type=float, default=16.0)
    parser.add_argument("--wait-for-gpu", type=float, default=0.0, help="Poll interval (s) if GPUs are currently busy")
    parser.add_argument("--grasp-port", type=int, default=None)
    parser.add_argument("--orch-port", type=int, default=None)

    parser.add_argument("--check-env", action="store_true", help="CPU-only pre-flight check without starting GPU processes")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved commands without executing")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.robolab_python is None:
        args.robolab_python = args.robolab_dir / ".venv" / "bin" / "python"
    spec = load_task_spec(args.task_spec, task_filter=args.tasks, num_runs_override=args.num_runs)
    if args.check_env:
        return check_environment(args, spec)
    return run_suite(args, spec)


if __name__ == "__main__":
    raise SystemExit(main())
