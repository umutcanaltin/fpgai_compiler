"""Export original audited hardware-RL experiment evidence, without Vitis."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
from math import isfinite
from collections import Counter
from .hardware_experiment import _rebuild, audit_job, _full_acceptance, _case_tool_identity
from .hardware_campaign import _read_jsonl, _regular_file, _write_json_new
from ..evaluation.hardware_compare import paired_summary
from ..evaluation.hardware_statistics import PRIMARY_CONTRASTS, paired_budget_rows, summarize_budget
from ..evaluation.hardware_pareto import frontier, compare_frontiers
from ..evaluation.hardware_anytime import anytime_rows, summarize_anytime
from ..evaluation.hardware_latency_decomposition import decompose_pair, summarize_decomposition
from ..evaluation.hardware_search_efficiency import efficiency_rows, summarize_efficiency, TARGET_FACTORS
from ..evaluation.hardware_episodic_tables import episode_tables, window_tables


def _csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if fields:
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, sort_keys=True, allow_nan=False)
                                 if isinstance(v, (dict, list)) else v for k, v in row.items()})


def _vendor_seconds(trials):
    """Descriptive recorded vendor subprocess duration; no wall-time extrapolation."""
    seconds = []
    for trial in trials:
        record = json.loads(_regular_file(Path(trial["native_case"]) / "vitis_invocation.json").read_text())
        duration = record.get("duration_seconds")
        if type(duration) not in (int, float) or not isfinite(duration) or duration < 0:
            return None
        seconds.append(float(duration))
    return sum(seconds)


def _treatment(job):
    plan = job["plan"]
    prefix, suffix = f"s{plan['seed']}_", f"_{plan['split']}"
    if not job["id"].startswith(prefix) or not job["id"].endswith(suffix):
        raise ValueError("Original job treatment label is not canonical")
    return job["id"][len(prefix):-len(suffix)]


def _cost_rows(saved, runs):
    cohorts = {}
    for job in saved["jobs"]:
        if "plan" not in job:
            continue
        p = job["plan"]
        key = (p["seed"], "ppo" if "learning_curve_checkpoint_episodes" in job else _treatment(job))
        row = cohorts.setdefault(key, {"seed": key[0], "treatment": key[1],
                                      "planned_training_calls": 0, "planned_validation_calls": 0,
                                      "planned_test_calls": 0, "audited_training_calls": 0,
                                      "audited_validation_calls": 0, "audited_test_calls": 0,
                                      "planned_jobs": 0, "audited_jobs": 0,
                                      "recorded_vendor_seconds": 0.,
                                      "planned_learning_curve_calls": 0, "audited_learning_curve_calls": 0})
        split = "training" if p["split"] == "train" else p["split"]
        row[f"planned_{split}_calls"] += p["planned_max_original_vitis_calls"]
        row["planned_jobs"] += 1
        if "learning_curve_checkpoint_episodes" in job:
            row["planned_learning_curve_calls"] += p["planned_max_original_vitis_calls"]
        if job["id"] in runs:
            run = runs[job["id"]]
            row[f"audited_{split}_calls"] += run["audit"]["original_native_cases_replayed"]
            row["audited_jobs"] += 1
            if "learning_curve_checkpoint_episodes" in job:
                row["audited_learning_curve_calls"] += run["audit"]["original_native_cases_replayed"]
            if row["recorded_vendor_seconds"] is None or run["recorded_vendor_seconds"] is None:
                row["recorded_vendor_seconds"] = None
            else:
                row["recorded_vendor_seconds"] += run["recorded_vendor_seconds"]
    for row in cohorts.values():
        row["complete"] = row["planned_jobs"] == row["audited_jobs"]
        row["audited_total_calls"] = sum(row[f"audited_{s}_calls"] for s in ("training", "validation", "test"))
        row["planned_total_calls"] = sum(row[f"planned_{s}_calls"] for s in ("training", "validation", "test"))
    return list(cohorts.values())


def _verify_matched_initialization(a, b):
    """Every same-seed neural treatment uses the identical initialized tensors."""
    ma, mb = a["metadata"], b["metadata"]
    if ma["runtime_identity"] != mb["runtime_identity"]:
        raise ValueError("Paired jobs used differing numerical runtime settings")
    from ..agents.hardware_algorithms import BASELINE_METHODS
    neural_a, neural_b = ma["method"] not in BASELINE_METHODS, mb["method"] not in BASELINE_METHODS
    for meta, neural in ((ma,neural_a),(mb,neural_b)):
        digest=meta.get("initial_policy_sha256")
        if neural and (not isinstance(digest,str) or len(digest)!=64):
            raise ValueError("Neural treatment lacks original seeded tensor digest")
        if not neural and digest is not None:
            raise ValueError("Classical treatment unexpectedly declares neural initialization")
    if neural_a and neural_b and ma["initial_policy_sha256"]!=mb["initial_policy_sha256"]:
        raise ValueError("Matched neural algorithms/ablations did not start from identical seeded tensors")


def _learning_curve_rows(saved, runs, tasks):
    registration = saved.get("registered_learning_curve", {})
    if not registration.get("enabled"):
        return []
    seeds = saved["options"]["seeds"]
    validation = [t.id for t in tasks if t.split == "validation"]
    train_count = max(registration["checkpoint_episodes"])
    rows = []
    def by_task(run):
        return {e["task_id"]: run["trials_by_episode"][e["episode"]] for e in run["episodes"]}
    for count in registration["checkpoint_episodes"]:
        pairs = []
        matched_seeds = []
        for seed in seeds:
            baseline = f"s{seed}_untrained_gnn_validation"
            label = ("untrained_gnn" if count == 0 else "ppo" if count == train_count
                     else f"ppo_checkpoint_{count:04d}")
            candidate = f"s{seed}_{label}_validation"
            if baseline not in runs or candidate not in runs:
                continue
            a, b = runs[baseline], runs[candidate]
            if count != 0:
                _verify_matched_initialization(a, b)
                paired_summary(a, b)
            calls = b["metadata"]["original_vitis_calls_per_episode"]
            pairs.extend(x for x in paired_budget_rows(
                by_task(a), by_task(b), seed=seed, split="validation",
                baseline_label="untrained_gnn", candidate_label=label,
                calls=calls) if x["budget"] == calls)
            matched_seeds.append(seed)
        stats = summarize_budget(pairs, expected_seeds=seeds,
                                 expected_tasks=validation, request_intervals=False)
        training_calls = count * next(j["plan"]["original_vitis_calls_per_episode"]
                                      for j in saved["jobs"] if j["plan"]["split"] == "train")
        rows.append({"checkpoint_completed_training_episodes": count,
                     "training_native_calls_per_seed_at_checkpoint": training_calls,
                     "matched_seeds": matched_seeds, "registered_seed_count": len(seeds),
                     "registered_validation_task_count": len(validation),
                     "status": "COMPLETE_MATCHED_COHORT" if stats else "INCOMPLETE_MATCHED_COHORT",
                     "checkpoint_selection_permitted": False, **(stats or {})})
    return rows


def report(saved, output):
    if saved.get("options",{}).get("reward_mode")=="dense_frequency":
        raise ValueError("Frequency study requires hardware_frequency report, not latency-primary report")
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
            if any(dependency not in runs for dependency in job.get("requires", ())):
                raise ValueError("A preregistered predecessor lacks complete independent audit")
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
            vendor_seconds = _vendor_seconds(trials)
            status = {"job": ident, "status": "AUDITED_COMPLETE",
                             "native_calls": len(trials),
                             "qualified_calls": sum(bool(t["qualified"]) for t in trials),
                             "feasible_episode_count": sum(e["best_qualified_latency_ns"] is not None for e in episodes),
                             "gate_failure_counts": dict(failures),
                             "recorded_vendor_seconds": vendor_seconds}
            prefix = {"job": ident, "seed": meta["seed"], "method": meta["method"],
                      "split": meta["split"]}
            local_episodes = []
            for i, episode in enumerate(episodes):
                window = episodes[max(0, i-19):i+1]
                denominator = sum(e["native_calls"] for e in window)
                local_episodes.append({**episode, **prefix,
                                     "rolling_20_qualified_fraction": sum(e["qualified_calls"] for e in window)/denominator})
            runs[ident] = {"metadata": meta, "episodes": episodes,
                           "trials_by_episode": grouped, "audit": verdict, "root": str(root),
                           "recorded_vendor_seconds": vendor_seconds}
            statuses.append(status)
            trial_rows.extend({**t, **prefix} for t in trials)
            episode_rows.extend(local_episodes)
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
    job_index = {j["id"]: j for j in saved["jobs"]}
    budget_rows = []
    decomposition = []
    pareto_rows, pareto_pairs = [], []
    fronts = {}
    for ident, run in runs.items():
        meta = run["metadata"]
        if meta["split"] != "train" and "learning_curve_checkpoint_episodes" not in job_index[ident]:
            cohorts.setdefault((meta["seed"], meta["split"]), []).append(ident)
            for episode in run["episodes"]:
                group = run["trials_by_episode"][episode["episode"]]
                for budget in range(1, len(group)+1):
                    points = frontier(group[:budget])
                    fronts[ident, episode["task_id"], budget] = points
                    pareto_rows.append({"job": ident, "seed": meta["seed"], "split": meta["split"],
                                        "task_id": episode["task_id"], "budget": budget,
                                        "frontier_size": len(points), "frontier": points})
    for (seed, split), ids in sorted(cohorts.items()):
        def order(ident):
            method = runs[ident]["metadata"]["method"]
            return (0 if method == "random" else 1 if method in NO_CHECKPOINT_METHODS else 2, ident)
        for baseline_id, candidate_id in combinations(sorted(ids, key=order), 2):
            _verify_matched_initialization(runs[baseline_id], runs[candidate_id])
            rows, summary = paired_summary(runs[baseline_id], runs[candidate_id])
            pair_rows.extend({**row, "baseline_job": baseline_id, "candidate_job": candidate_id,
                              "seed": seed, "split": split} for row in rows)
            pairs.append({"baseline_job": baseline_id, "candidate_job": candidate_id, **summary})
            for episode in runs[baseline_id]["episodes"]:
                task_id = episode["task_id"]
                for budget in range(1, episode["native_calls"]+1):
                    pareto_pairs.append({"baseline_job": baseline_id, "candidate_job": candidate_id,
                                         "seed": seed, "split": split, "task_id": task_id, "budget": budget,
                                         **compare_frontiers(fronts[baseline_id, task_id, budget],
                                                             fronts[candidate_id, task_id, budget])})
            def by_task(run):
                values = {e["task_id"]: run["trials_by_episode"][e["episode"]] for e in run["episodes"]}
                if len(values) != len(run["episodes"]):
                    raise ValueError("Registered heldout report requires one episode per graph and seed")
                return values
            a,b=by_task(runs[baseline_id]),by_task(runs[candidate_id])
            baseline,candidate=_treatment(job_index[baseline_id]),_treatment(job_index[candidate_id])
            calls=runs[baseline_id]["metadata"]["original_vitis_calls_per_episode"]
            budget_rows.extend(paired_budget_rows(a,b,seed=seed,split=split,
                baseline_label=baseline,candidate_label=candidate,calls=calls))
            if (baseline,candidate) in PRIMARY_CONTRASTS:
                for task_id in sorted(a):
                    application=task_id in saved.get("trained_application_kind_by_task",{})
                    cohort=split+("_trained_application" if application else "_base")
                    for budget in sorted({1,calls}):
                        decomposition.append(decompose_pair(a[task_id],b[task_id],seed=seed,
                            task_id=task_id,baseline=baseline,candidate=candidate,budget=budget,cohort=cohort))
    # Keep incomplete seed/task rectangles explicit, including primary pairs
    # for which no job has yet completed. No available-case aggregation.
    curves = []
    grouped_budget = {}
    for row in budget_rows:
        key = (row["split"], row["baseline"], row["candidate"], row["budget"])
        grouped_budget.setdefault(key, []).append(row)
    for (split, baseline, candidate, budget), rows in sorted(grouped_budget.items()):
        expected_tasks = [t.id for t in tasks if t.split == split]
        final_budget = max(j["plan"]["original_vitis_calls_per_episode"]
                           for j in saved["jobs"] if j["plan"]["split"] == split)
        primary = (split == "test" and (baseline, candidate) in PRIMARY_CONTRASTS and budget == final_budget
                   and not saved.get("trained_application_kind_by_task"))
        stats = summarize_budget(rows, expected_seeds=saved["options"]["seeds"],
                                 expected_tasks=expected_tasks, request_intervals=primary)
        curves.append({"split": split, "baseline": baseline, "candidate": candidate,
                       "budget": budget, "primary_endpoint": primary,
                       "status": "COMPLETE_MATCHED_COHORT" if stats is not None else "INCOMPLETE_MATCHED_COHORT",
                       **(stats or {})})
    topology_rows = []
    strata = saved.get("heldout_topology_stratum_by_task", {})
    families = saved.get("operator_family_by_task", {})
    workload = saved.get("workload_provenance_by_task", {})
    for (split, baseline, candidate, budget), rows in sorted(grouped_budget.items()):
        if (baseline, candidate) not in PRIMARY_CONTRASTS:
            continue
        final_budget = max(j["plan"]["original_vitis_calls_per_episode"]
                           for j in saved["jobs"] if j["plan"]["split"] == split)
        if budget != final_budget:
            continue
        expected = [t.id for t in tasks if t.split == split]
        for dimension, labels in (("ordered_topology", strata), ("operator_family", families),
                                  ("workload_provenance", workload)):
            for label in sorted({labels[t] for t in expected if t in labels}):
                cohort = [t for t in expected if labels.get(t) == label]
                values = [r for r in rows if r["task_id"] in cohort]
                stats = summarize_budget(values, expected_seeds=saved["options"]["seeds"],
                                         expected_tasks=cohort, request_intervals=False)
                topology_rows.append({"split": split, "baseline": baseline, "candidate": candidate,
                                      "budget": budget, "dimension": dimension, "stratum": label,
                                      "registered_tasks": len(cohort),
                                      "status": "COMPLETE_MATCHED_COHORT" if stats else "INCOMPLETE_MATCHED_COHORT",
                                      **(stats or {})})
    primary_results = []
    if saved.get("options", {}).get("profile") == "full":
        for baseline, candidate in PRIMARY_CONTRASTS:
            if saved.get("trained_application_kind_by_task"):
                registered = saved["registered_analysis"]["primary_test_task_ids"]
                budget = max(j["plan"]["original_vitis_calls_per_episode"] for j in saved["jobs"] if j["plan"]["split"] == "test")
                rows = [x for x in grouped_budget.get(("test", baseline, candidate, budget), ()) if x["task_id"] in registered]
                stats = summarize_budget(rows, expected_seeds=saved["options"]["seeds"], expected_tasks=registered,
                                         request_intervals=True)
                primary_results.append({"baseline": baseline, "candidate": candidate, "split": "test", "budget": budget,
                    "primary_endpoint": True, "workload_scope": "base_catalog_only",
                    "status": "COMPLETE_MATCHED_COHORT" if stats else "INCOMPLETE_MATCHED_COHORT", **(stats or {})})
                continue
            match = next((x for x in curves if x["primary_endpoint"] and
                          (x["baseline"], x["candidate"]) == (baseline, candidate)), None)
            primary_results.append(match if match is not None else {
                "baseline": baseline, "candidate": candidate,
                "split": "test", "status": "NO_COMPLETE_MATCHED_EVIDENCE"})
    # Search efficiency is evaluated against each registered classical control
    # at its own final-budget reference, with no target access by the policy.
    search_rows, search_summary = [], []
    if saved.get("options", {}).get("profile") == "full":
        registered = saved["registered_analysis"]["primary_test_task_ids"]
        seeds = saved["options"]["seeds"]
        calls = max(j["plan"]["original_vitis_calls_per_episode"] for j in saved["jobs"] if j["plan"]["split"] == "test")
        controls = sorted({_treatment(j) for j in saved["jobs"]
                           if j["plan"]["split"] == "test" and j["plan"]["method"] in NO_CHECKPOINT_METHODS})
        for control in controls:
            matched = [r for r in budget_rows if r["split"]=="test" and r["task_id"] in registered
                       and r["baseline"]==control and r["candidate"]=="ppo"]
            evidence = efficiency_rows(matched, calls=calls)
            search_rows.extend(evidence)
            for factor in TARGET_FACTORS:
                stats = summarize_efficiency([r for r in evidence if r["target_factor"]==factor],
                                              expected_seeds=seeds, expected_tasks=registered)
                search_summary.append({"baseline":control,"candidate":"ppo","target_factor":factor,
                                       "status":"COMPLETE_MATCHED_COHORT" if stats else "INCOMPLETE_MATCHED_COHORT",
                                       **(stats or {})})
    # Secondary anytime endpoints retain incomplete contrasts without an available-case mean.
    anytime, anytime_summary = [], []
    for split,baseline,candidate in sorted({(r["split"],r["baseline"],r["candidate"]) for r in budget_rows}):
        calls=max(j["plan"]["original_vitis_calls_per_episode"] for j in saved["jobs"] if j["plan"]["split"]==split)
        for cohort in ("base","trained_application"):
            registered=[t.id for t in tasks if t.split==split and
                (t.id in saved.get("trained_application_kind_by_task",{}))==(cohort=="trained_application")]
            if not registered:continue
            values=anytime_rows([r for r in budget_rows if (r["split"],r["baseline"],r["candidate"])==(split,baseline,candidate)
                and r["task_id"] in registered],calls=calls)
            anytime.extend({**r,"cohort":cohort} for r in values)
            stats=summarize_anytime(values,expected_seeds=saved["options"]["seeds"],expected_tasks=registered)
            anytime_summary.append({"split":split,"baseline":baseline,"candidate":candidate,"cohort":cohort,
                "status":"COMPLETE_MATCHED_COHORT" if stats is not None else "INCOMPLETE_MATCHED_COHORT",**(stats or {})})
    decomposition_summary=[]
    for cohort in sorted({r["cohort"] for r in decomposition}):
        split,kind=cohort.split("_",1)
        registered=[t.id for t in tasks if t.split==split and
            (t.id in saved.get("trained_application_kind_by_task",{}))==(kind=="trained_application")]
        expected={(seed,t) for seed in saved["options"]["seeds"] for t in registered}
        for baseline,candidate,budget in sorted({(r["baseline"],r["candidate"],r["budget"]) for r in decomposition if r["cohort"]==cohort}):
            values=[r for r in decomposition if (r["cohort"],r["baseline"],r["candidate"],r["budget"])==(cohort,baseline,candidate,budget)]
            actual={(r["seed"],r["task_id"]) for r in values}
            if len(actual)!=len(values) or not actual<=expected:
                raise ValueError("Duplicated or unexpected decomposition cell")
            if actual==expected:
                decomposition_summary.extend({**r,"status":"COMPLETE_MATCHED_COHORT"} for r in
                    summarize_decomposition(values,seeds=saved["options"]["seeds"],cohorts={cohort:registered}))
            else:
                decomposition_summary.append({"cohort":cohort,"baseline":baseline,"candidate":candidate,"budget":budget,
                    "status":"INCOMPLETE_MATCHED_COHORT","registered_pairs":len(expected),"available_pairs":len(actual)})
    paper_episodes, paper_steps = [], []
    for job in saved["jobs"]:
        if job["id"] not in runs:
            continue
        run = runs[job["id"]]
        episodes, steps = episode_tables(job, run["episodes"], [t for i in sorted(run["trials_by_episode"]) for t in run["trials_by_episode"][i]])
        paper_episodes.extend(episodes); paper_steps.extend(steps)
    costs = _cost_rows(saved, runs)
    learning_curve = _learning_curve_rows(saved, runs, tasks)
    summary = {"schema": "fpgai-research/hardware-rl-experiment-report/v1",
               "source_revision_sha": saved["source_revision_sha"],
               "native_calls_by_reporter": 0,
               "planned_jobs": len(saved["jobs"]), "audited_jobs": len(runs),
               "complete_experiment": len(runs) == len(saved["jobs"]),
               "job_status": statuses, "paired_comparisons": pairs,
               "registered_analysis": saved.get("registered_analysis"),
               "registered_search_efficiency": saved.get("registered_search_efficiency"),
               "search_efficiency_endpoints": search_summary,
               "secondary_anytime_endpoints": anytime_summary,
               "secondary_latency_decomposition": decomposition_summary,
               "primary_test_endpoints": primary_results,
               "matched_budget_summary_rows": len(curves),
               "secondary_topology_and_family_rows": len(topology_rows),
               "validation_learning_curve": learning_curve,
               "paper_episode_rows":len(paper_episodes), "paper_episode_step_rows":len(paper_steps),
               "paper_episode_tables_complete_study":len(runs)==len(saved["jobs"]),
               "pareto_frontier_rows": len(pareto_rows), "paired_pareto_coverage_rows": len(pareto_pairs),
               "registered_secondary_pareto": saved.get("registered_secondary_pareto"),
               "registered_contract_representation": saved.get("registered_contract_representation"),
               "trained_application_kind_by_task": saved.get("trained_application_kind_by_task", {}),
               "native_application_classification_accuracy_measured": False,
               "training_costs_included_in_evaluation_call_budget": False,
               "reported_vendor_duration_excludes_python_and_version_probe": True,
               "physical_fpga_measurements": False,
               "statistical_superiority_claimed": False}
    output.mkdir(parents=True, exist_ok=False)
    _csv(output / "trials.csv", trial_rows)
    _csv(output / "episodes.csv", episode_rows)
    _csv(output / "paper_episode_rewards.csv", paper_episodes)
    _csv(output / "paper_episode_anytime.csv", paper_steps)
    _csv(output / "paper_episode_blocks.csv", window_tables(paper_episodes))
    _csv(output / "paired_heldout.csv", pair_rows)
    _csv(output / "paired_budget_trials.csv", budget_rows)
    _csv(output / "matched_budget_curves.csv", curves)
    _csv(output / "native_costs_by_treatment.csv", costs)
    _csv(output / "search_efficiency_trials.csv", search_rows)
    _csv(output / "search_efficiency_summary.csv", search_summary)
    _csv(output / "anytime_trials.csv", anytime)
    _csv(output / "anytime_summary.csv", anytime_summary)
    _csv(output / "latency_decomposition_trials.csv", decomposition)
    _csv(output / "latency_decomposition_summary.csv", decomposition_summary)
    _csv(output / "heldout_strata.csv", topology_rows)
    _csv(output / "validation_learning_curve.csv", learning_curve)
    _csv(output / "pareto_frontiers.csv", pareto_rows)
    _csv(output / "paired_pareto_coverage.csv", pareto_pairs)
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
