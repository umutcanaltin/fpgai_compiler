"""Export original audited hardware-RL experiment evidence, without Vitis."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
from collections import Counter
from .hardware_experiment import _rebuild, audit_job, _full_acceptance, _case_tool_identity
from .hardware_campaign import _read_jsonl, _regular_file, _write_json_new
from ..evaluation.hardware_compare import paired_summary


def _csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if fields:
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, sort_keys=True, allow_nan=False)
                                 if isinstance(v, (dict, list)) else v for k, v in row.items()})


def report(saved, output):
    tasks = _rebuild(saved)
    acceptance = (_full_acceptance(saved, tasks)
                  if saved.get("options", {}).get("profile") == "full" else None)
    output = Path(output).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Evidence export is create-only")
    runs, statuses, trial_rows, episode_rows, pair_rows, pairs = {}, [], [], [], [], []
    for job in saved["jobs"]:
        ident, root = job["id"], Path(job["root"])
        if not root.exists():
            statuses.append({"job": ident, "status": "NOT_RUN"})
            continue
        try:
            verdict = audit_job(job, tasks)
            meta = json.loads(_regular_file(root / "campaign.json").read_text())
            episodes = _read_jsonl(root / "episodes.jsonl")
            trials = _read_jsonl(root / "trials.jsonl")
            if acceptance is not None and _case_tool_identity(trials) != acceptance["tool_identity"]:
                raise ValueError("Original full-study tool identity differs from accepted smoke")
            grouped = {}
            for trial in trials:
                grouped.setdefault(trial["episode"], []).append(trial)
            failures = Counter(gate for row in trials
                               for gate in row["original_audit"]["gate_failures"])
            runs[ident] = {"metadata": meta, "episodes": episodes,
                           "trials_by_episode": grouped, "audit": verdict, "root": str(root)}
            statuses.append({"job": ident, "status": "AUDITED_COMPLETE",
                             "native_calls": len(trials),
                             "qualified_calls": sum(bool(t["qualified"]) for t in trials),
                             "feasible_episode_count": sum(e["best_qualified_latency_ns"] is not None for e in episodes),
                             "gate_failure_counts": dict(failures)})
            prefix = {"job": ident, "seed": meta["seed"], "method": meta["method"],
                      "split": meta["split"]}
            trial_rows.extend({**t, **prefix} for t in trials)
            for i, episode in enumerate(episodes):
                window = episodes[max(0, i-19):i+1]
                denominator = sum(e["native_calls"] for e in window)
                episode_rows.append({**episode, **prefix,
                                     "rolling_20_qualified_fraction": sum(e["qualified_calls"] for e in window)/denominator})
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            runs.pop(ident, None)
            statuses.append({"job": ident, "status": "NOT_AUDITED_COMPLETE",
                             "reason": str(error)})
    # Matched within-seed/split pairs against every classical and untrained
    # control, and between learned methods/representation ablations.
    # This is descriptive and keeps censored outcomes; never aggregate
    # heterogeneous absolute latency or claim statistical superiority.
    from itertools import combinations
    from ..agents.hardware_algorithms import NO_CHECKPOINT_METHODS
    cohorts = {}
    for ident, run in runs.items():
        meta = run["metadata"]
        if meta["split"] != "train":
            cohorts.setdefault((meta["seed"], meta["split"]), []).append(ident)
    for (seed, split), ids in sorted(cohorts.items()):
        def order(ident):
            method = runs[ident]["metadata"]["method"]
            return (0 if method == "random" else 1 if method in NO_CHECKPOINT_METHODS else 2, ident)
        for baseline_id, candidate_id in combinations(sorted(ids, key=order), 2):
            rows, summary = paired_summary(runs[baseline_id], runs[candidate_id])
            pair_rows.extend({**row, "baseline_job": baseline_id, "candidate_job": candidate_id,
                              "seed": seed, "split": split} for row in rows)
            pairs.append({"baseline_job": baseline_id, "candidate_job": candidate_id, **summary})
    summary = {"schema": "fpgai-research/hardware-rl-experiment-report/v1",
               "source_revision_sha": saved["source_revision_sha"],
               "native_calls_by_reporter": 0,
               "planned_jobs": len(saved["jobs"]), "audited_jobs": len(runs),
               "complete_experiment": len(runs) == len(saved["jobs"]),
               "job_status": statuses, "paired_comparisons": pairs,
               "physical_fpga_measurements": False,
               "statistical_superiority_claimed": False}
    output.mkdir(parents=True, exist_ok=False)
    _csv(output / "trials.csv", trial_rows)
    _csv(output / "episodes.csv", episode_rows)
    _csv(output / "paired_heldout.csv", pair_rows)
    _write_json_new(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        saved = json.loads(_regular_file(Path(args.plan_file)).read_text())
        result = report(saved, args.output)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f"Hardware report stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
