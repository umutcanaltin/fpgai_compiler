#!/usr/bin/env bash
# Explicit foreground main-study launch. No CI, no implicit supplementary
# studies, no retries, no deletion of original audit evidence.
set -euo pipefail
umask 077
if [[ $# != 3 || ! -f pyproject.toml || ! -d rl_environment ]]; then
    echo "Usage (from FPGAI checkout): bash scripts/run_hardware_rl_long_main_local.sh FRESH_ROOT FIRST_PPO_EPISODES EXACT_TOTAL_HLS_CALLS" >&2
    exit 2
fi
root="$(realpath -m -- "$1")"
episodes="$2"
authorized="$3"
if [[ "$root" == "/" || -e "$root" || -L "$1" ||
      ! "$episodes" =~ ^[1-9][0-9]{0,3}$ || ! "$authorized" =~ ^[1-9][0-9]{0,5}$ ]]; then
    echo "Require a fresh experiment root and bounded explicit integer authorization" >&2; exit 2
fi
if (( episodes > 1000 )); then echo "Maximum 1000 episodes in the registered job" >&2; exit 2; fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Tracked source is dirty; refuse scientific registration" >&2; exit 2
fi
repo="$(pwd -P)"
if [[ "$root" == "$repo" || "$root" == "$repo/"* ]]; then
    echo "Keep original native evidence outside the repository" >&2; exit 2
fi
if (( authorized != 160 + episodes * 10 )); then
    echo "Expected explicit initial authorization: 160 smoke + $((episodes*10)) PPO calls" >&2; exit 2
fi
report="$(mktemp -d "$HOME/fpgai-rl-long-main-XXXXXXXX")"
archive="$report.zip"
finish() {
    local rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$report/exit-code.txt"
    printf '%s\n' "$root" > "$report/experiment-root.txt"
    for name in smoke_plan.json full_plan.json; do
        if [[ -f "$root/$name" && ! -L "$root/$name" ]]; then
            cp -- "$root/$name" "$report/$name" || true
        fi
    done
    if [[ -d "$root" ]]; then
        du -sh "$root" > "$report/storage.txt" || true
        df -h "$root" >> "$report/storage.txt" || true
    fi
    if (cd "$(dirname "$report")" && zip -qr "$archive" "$(basename "$report")"); then
        printf '\nExperiment root: %s\nExit: %s\nUPLOAD THIS ZIP: %s\n' "$root" "$rc" "$archive"
    else
        printf '\nZIP failed; diagnostic directory: %s\n' "$report" >&2
        if [[ "$rc" == 0 ]]; then rc=2; fi
    fi
    exit "$rc"
}
trap finish EXIT
{
    git rev-parse HEAD
    python -V
    python -m pip check
    command -v vitis_hls
    command -v vivado
} > "$report/environment.txt" 2>&1
vitis="$(command -v vitis_hls)"
export PYTHONUNBUFFERED=1
{
    python -c 'import numpy, onnx, onnxruntime, torch, gymnasium, pytest, matplotlib'
    python -m compileall -q rl_environment tests examples src/fpgai_research
    python -m pytest -q -rs tests/test_rl_hardware*.py tests/test_rl_full_hardware_space.py tests/test_rl_installed_cli_packaging.py
    python -m pytest -q -rs
    python -m rl_environment.runtime_contract
} 2>&1 | tee "$report/source-qualification.log"
mkdir -- "$root"
common=(--clock-regime search --reward-mode dense_latency --reward-reference-ns 10000
        --ablations --contract-ablation --extended-controls --bottleneck-control --vitis "$vitis")
{
    python -m examples.make_hw_rl_scenario_demo "$root/smoke_catalog" --seed 111 --clock-ns 32
    python -m examples.make_hw_rl_benchmark_catalog "$root/catalog" --seed 111 --clock-ns 32 --topology-diverse --samples-per-task 8
    python -m rl_environment.experiments.hardware_experiment --profile smoke \
        --tasks "$root/smoke_catalog/tasks.json" --root "$root/smoke_native" \
        --plan-file "$root/smoke_plan.json" --seed 111 "${common[@]}"
    python -m rl_environment.experiments.hardware_experiment --profile full \
        --tasks "$root/catalog/tasks.json" --root "$root/full_native" \
        --plan-file "$root/full_plan.json" --smoke-plan "$root/smoke_plan.json" \
        --long-training --learning-curve --seed 111 --seed 222 --seed 333 --seed 444 --seed 555 "${common[@]}"
    python - "$root" "$episodes" "$authorized" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); count=int(sys.argv[2]); total=int(sys.argv[3])
smoke=json.loads((root/"smoke_plan.json").read_text())
full=json.loads((root/"full_plan.json").read_text())
job=next(j for j in full["jobs"] if j["id"]=="s111_ppo_train")
assert job["plan"]["episodes"]==1000
assert job["plan"]["original_vitis_calls_per_episode"]==10
assert smoke["total_native_call_budget"]==160
assert smoke["total_native_call_budget"]+count*10==total
print("Registered full main-study HLS budget:",full["total_native_call_budget"],flush=True)
print("This foreground launch authorization:",total,flush=True)
PY
} 2>&1 | tee "$report/registration.log"
python -m rl_environment.experiments.hardware_experiment \
    --plan-file "$root/smoke_plan.json" --run-smoke --authorize-calls 160 \
    2>&1 | tee "$report/native-smoke.log"
python -m rl_environment.experiments.hardware_experiment \
    --plan-file "$root/full_plan.json" --run-job s111_ppo_train \
    --stop-after-episodes "$episodes" --authorize-calls "$((episodes*10))" \
    2>&1 | tee "$report/native-training.log"
python -m rl_environment.experiments.hardware_episode_export \
    --plan-file "$root/full_plan.json" --job s111_ppo_train --output "$report/paper-tables" \
    2>&1 | tee "$report/episode-export.log"
echo "Initial main-study segment completed; remaining jobs require explicit authorization."
