#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run from a server checkout with an existing RoboTwin installation.
# ROBOTWIN_ROOT and ROBOTWIN_PYTHON select the simulator installation.
# A normal run uses an existing RoboTwin-compatible OpenPI policy server.
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$repo_root"

sim_python=${ROBOTWIN_PYTHON:-python}
proxy_python=${VOLO_PYTHON:-python}
proxy_host=127.0.0.1
proxy_port=${ROBOTWIN_PROXY_PORT:-8019}
vla_host=${ROBOTWIN_VLA_HOST:-127.0.0.1}
vla_port=${ROBOTWIN_VLA_PORT:-8002}
mode=${ROBOTWIN_MODE:-subgoal}
proxy_tools=()
if [[ -n "${ROBOTWIN_HARNESS_DIR:-}" ]]; then
    proxy_tools+=(--harness-dir "$ROBOTWIN_HARNESS_DIR")
fi
client=("$sim_python" -u -m examples.robotwin.robotwin_eval_client)
if [[ "${ROBOTWIN_TOOLS:-0}" == 1 ]]; then
    proxy_tools+=(--robotwin-tools)
    client+=(--robotwin-tools)
fi
smoke=false

for arg in "$@"; do
    case "$arg" in
        -h|--help) exec "${client[@]}" --help ;;
        --smoke) smoke=true ;;
    esac
done

mkdir -p results/robotwin
run_dir=$(mktemp -d "$repo_root/results/robotwin/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
git rev-parse HEAD > "$run_dir/git-sha.txt"
git status --porcelain > "$run_dir/git-status.txt"
printf 'RoboTwin run directory: %s\n' "$run_dir"

if [[ "$smoke" == true ]]; then
    "${client[@]}" --output-dir "$run_dir/eval" "$@" 2>&1 | tee "$run_dir/eval.log"
    exit
fi

# Reset SIGINT in the background process so asyncio can close active sessions
# and flush their results before it exits.
proxy=("$proxy_python" -u -c '
import signal

from vlm_orchestrator.cli import main

signal.signal(signal.SIGINT, signal.default_int_handler)
try:
    main()
except KeyboardInterrupt:
    pass
' --env robotwin --mode "$mode"
       "${proxy_tools[@]}"
       --host "$proxy_host" --port "$proxy_port" --vla-host "$vla_host"
       --vla-port "$vla_port" --log-dir "$run_dir/proxy")
"${proxy[@]}" > "$run_dir/proxy.log" 2>&1 &
proxy_pid=$!

cleanup() {
    if kill -INT "$proxy_pid" 2>/dev/null; then
        for (( attempt=0; attempt<10; attempt++ )); do
            kill -0 "$proxy_pid" 2>/dev/null || break
            sleep 1
        done
        kill -TERM "$proxy_pid" 2>/dev/null || true
    fi
    wait "$proxy_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# This line is logged after the frontend has bound the port. Its presence in
# this run's log confirms that the requested port belongs to this process.
for (( attempt=0; attempt<60; attempt++ )); do
    if ! kill -0 "$proxy_pid" 2>/dev/null; then
        break
    fi
    if grep -Fq "OpenpiWsFrontend listening on $proxy_host:$proxy_port" "$run_dir/proxy.log"; then
        "${client[@]}" --output-dir "$run_dir/eval" "$@" \
            --host "$proxy_host" --port "$proxy_port" 2>&1 | tee "$run_dir/eval.log"
        exit
    fi
    sleep 1
done

printf 'VoLo proxy failed to start. Inspect %s/proxy.log\n' "$run_dir" >&2
exit 1
