#!/usr/bin/env bash
# Source-only local qualification with a small diagnostic archive, even on failure.
# No GitHub Actions, tool version probes, native execution or training.
set -euo pipefail
umask 077
if [[ $# -lt 1 || ! -f pyproject.toml || ! -d rl_environment ]]; then
  echo "From repository root: bash scripts/run_hardware_rl_local_qualification.sh FRESH_ROOT [setup flags]" >&2
  exit 2
fi
root="$1"; shift
if [[ -z "$root" || "$root" == "/" || -e "$root" || -L "$root" ]]; then
  echo "Require a fresh paper root; preserve previous evidence." >&2
  exit 2
fi
report="$(mktemp -d "$HOME/fpgai-rl-qualification-XXXXXXXX")"
archive="$report.tar.gz"
finish() {
  local rc=$?
  trap - EXIT
  printf '%s\n' "$rc" > "$report/exit-code.txt"
  # Copy only source-registration summaries from this newly allocated root.
  # Never copy original models, samples, RTL or native case trees.
  for name in setup.json execution_manifest.json paper_campaign_plan.json; do
    if [[ -f "$root/$name" && ! -L "$root/$name" ]]; then
      cp -- "$root/$name" "$report/$name" || true
    fi
  done
  if tar -czf "$archive" -C "$report" .; then
    printf '\nQualification exit: %s\nPaper root: %s\nDiagnostic archive: %s\n' "$rc" "$root" "$archive"
  else
    printf '\nArchive creation failed; diagnostics preserved: %s\n' "$report" >&2
    if [[ "$rc" == 0 ]]; then rc=2; fi
  fi
  exit "$rc"
}
trap finish EXIT
{
  printf 'Paper root: %s\n' "$root"
  git rev-parse HEAD
  git status --short --untracked-files=no
  python -V
  python -m pip check
  df -h .
  for tool in g++ vitis_hls vivado; do
    command -v "$tool" || printf 'Not on PATH: %s\n' "$tool"
  done
} > "$report/environment.txt" 2>&1 || true
printf 'Source-only qualification diagnostics: %s\n' "$report"
bash scripts/run_hardware_rl_paper_gate.sh "$root" "$@" 2>&1 | tee "$report/source-gate.log"
