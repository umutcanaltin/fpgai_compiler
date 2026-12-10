#!/usr/bin/env bash
# Complete source-only paper qualification. No native experiment authorized.
set -euo pipefail
if [[ ! -f pyproject.toml || ! -d rl_environment || ! -d src/fpgai_research ]]; then
  echo "Run from FPGAI repository root." >&2; exit 2
fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "Tracked source dirty; refuse original setup." >&2; exit 2
fi
if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/run_hardware_rl_paper_gate.sh build/FRESH_ROOT [setup flags]" >&2; exit 2
fi
root="$1"; shift
if [[ -z "$root" || "$root" == "/" || -e "$root" || -L "$root" ]]; then
  echo "Require a fresh private build root." >&2; exit 2
fi
python -c 'import numpy, onnx, onnxruntime, torch, gymnasium, pytest, matplotlib; print("Paper dependencies available")'
python -m compileall -q rl_environment tests examples src/fpgai_research
python -m pytest -q -rs tests/test_rl_hardware*.py tests/test_rl_full_hardware_space.py tests/test_rl_installed_cli_packaging.py
python -m pytest -q -rs
python -m rl_environment.runtime_contract
python -m rl_environment.experiments.hardware_paper_setup --root "$root" "$@"
python -m rl_environment.experiments.hardware_paper_setup --root "$root" --status
# Reconcile every registered phase and tool budget before native execution.
manifest_tmp="$(mktemp "$root/.execution_manifest.XXXXXX")"
trap 'rm -f -- "$manifest_tmp"' EXIT
python -m rl_environment.experiments.hardware_execution_manifest --root "$root" > "$manifest_tmp"
ln -- "$manifest_tmp" "$root/execution_manifest.json"
rm -- "$manifest_tmp"
trap - EXIT
campaign_tmp="$(mktemp "$root/.paper_campaign.XXXXXX")"
trap 'rm -f -- "$campaign_tmp"' EXIT
python -m rl_environment.experiments.hardware_paper_campaign --root "$root" --plan > "$campaign_tmp"
ln -- "$campaign_tmp" "$root/paper_campaign_plan.json"
rm -- "$campaign_tmp"
trap - EXIT
python -m rl_environment.experiments.hardware_paper_campaign --root "$root" --launch-info
echo "Source-only gate completed. Original native smoke and training remain unauthorized."
