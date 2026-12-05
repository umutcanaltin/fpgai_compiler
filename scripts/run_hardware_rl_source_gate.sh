#!/usr/bin/env bash
# Source-only CPU verification and create-only hardware RL smoke planning.
# This script never requests native synthesis. Use the separate --run-smoke
# foreground command only after reviewing the verified plan.
set -euo pipefail

if [[ ! -f pyproject.toml || ! -d rl_environment || ! -d src/fpgai_research ]]; then
  echo "Run from the FPGAI compiler repository root." >&2
  exit 2
fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "Tracked Git files are dirty; refuse source-pinned experiment." >&2
  exit 2
fi
if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/run_hardware_rl_source_gate.sh build/FRESH_PREFIX [--extended-controls] [--ablations] [--bottleneck-control] [--contract-ablation]" >&2
  exit 2
fi
prefix="$1"
shift
for option in "$@"; do
  case "$option" in
    --extended-controls|--ablations|--bottleneck-control|--contract-ablation) ;;
    *) echo "Unsupported source gate option: $option" >&2; exit 2 ;;
  esac
done
if [[ -z "$prefix" || "$prefix" == "/" ]]; then
  echo "A fresh study prefix is required." >&2
  exit 2
fi
for target in "${prefix}_inputs" "${prefix}_native" "${prefix}_plan.json"; do
  if [[ -e "$target" || -L "$target" ]]; then
    echo "Preserve existing original study path: $target" >&2
    exit 2
  fi
done
printf '\n[FPGAI RL] Source revision: '
git rev-parse HEAD
python -c 'import numpy, onnx, torch, gymnasium, pytest; print("RL dependencies present:", torch.__version__, gymnasium.__version__, onnx.__version__)'
python -m compileall -q rl_environment tests examples src/fpgai_research
python -m pytest -q tests/test_rl_hardware*.py tests/test_rl_full_hardware_space.py tests/test_rl_installed_cli_packaging.py
python -m pytest -q
python -m rl_environment.runtime_contract
python -m examples.make_hw_rl_scenario_demo "${prefix}_inputs" --seed 111 --clock-ns 32
python -m rl_environment.experiments.hardware_experiment \
  --tasks "${prefix}_inputs/tasks.json" \
  --root "${prefix}_native" --plan-file "${prefix}_plan.json" "$@"
printf '\n[FPGAI RL] CPU/source gate passed. No native synthesis authorized by this script.\n'
