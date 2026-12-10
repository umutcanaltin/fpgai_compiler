"""Preregistered paired, crossed seed/task descriptive statistics; no vendor calls."""
from __future__ import annotations

from math import isfinite
import numpy as np
from .hardware_anytime import anytime_contract

PRIMARY_CONTRASTS = (("random", "ppo"), ("untrained_gnn", "ppo"))
BOOTSTRAP_SEED = 62031
BOOTSTRAP_REPLICATES = 4000
MIN_SEEDS_FOR_INTERVAL = 5
MIN_TASKS_FOR_INTERVAL = 10


def analysis_contract():
    return {
        "primary_split": "test",
        "primary_contrasts": [list(pair) for pair in PRIMARY_CONTRASTS],
        "primary_endpoint": "final_budget_feasibility_first_paired_win_score",
        "tie_score": .5,
        "latency_endpoint": "conditional_geometric_candidate_over_baseline_ratio",
        "interval_method": "crossed_seed_and_task_percentile_bootstrap_exploratory",
        "interval_scope": "primary_test_contrasts_at_final_budget_only",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "minimum_seeds_for_interval": MIN_SEEDS_FOR_INTERVAL,
        "minimum_tasks_for_interval": MIN_TASKS_FOR_INTERVAL,
        "p_values_or_confirmatory_significance_claims": False,
        "training_and_evaluation_native_costs_separate": True,
        "secondary_anytime_diagnostics": anytime_contract(),
    }


def _latency(value):
    if value is None:
        return np.nan
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError("Qualified latency must be finite and positive or null")
    return float(value)


def paired_budget_rows(baseline, candidate, *, seed, split, baseline_label,
                       candidate_label, calls):
    """One observation per seed/task/budget; no invented latency for failures."""
    if type(calls) is not int or calls < 1:
        raise ValueError("Positive integer native budget required")
    if set(baseline) != set(candidate) or not baseline:
        raise ValueError("Paired budget curves require identical nonempty task cohort")
    rows = []
    for task in sorted(baseline):
        a, b = baseline[task], candidate[task]
        if len(a) != calls or len(b) != calls:
            raise ValueError("Incomplete native-call budget for paired task")
        best_a = best_b = None
        for i, (ar, br) in enumerate(zip(a, b), 1):
            def next_best(row, best):
                value = _latency(row["qualified_latency_ns"])
                if bool(np.isfinite(value)) is not row["qualified"]:
                    raise ValueError("Qualified label and latency disagree")
                updated = min(best, value) if best is not None and np.isfinite(value) else (
                    float(value) if np.isfinite(value) else best)
                if row["best_qualified_latency_ns"] != updated:
                    raise ValueError("Best-so-far latency does not match native trial sequence")
                return updated
            best_a, best_b = next_best(ar, best_a), next_best(br, best_b)
            rows.append({"seed": seed, "split": split, "task_id": task,
                         "budget": i, "baseline": baseline_label, "candidate": candidate_label,
                         "baseline_best_ns": best_a, "candidate_best_ns": best_b})
    return rows


def summarize_budget(rows, *, expected_seeds, expected_tasks, request_intervals=True):
    """Require the entire registered seed x task rectangle, not available cases."""
    seeds, tasks = sorted(expected_seeds), sorted(expected_tasks)
    if not seeds or not tasks or len(set(seeds)) != len(seeds) or len(set(tasks)) != len(tasks):
        raise ValueError("Unique registered seeds and tasks required")
    if not rows:
        return None
    keys = [(r["seed"], r["task_id"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate seed/task measurement in matched budget")
    expected = {(s, t) for s in seeds for t in tasks}
    if not set(keys) <= expected:
        raise ValueError("Unexpected seed/task outside preregistered cohort")
    if set(keys) != expected:
        return None
    if len({(r["split"], r["budget"], r["baseline"], r["candidate"]) for r in rows}) != 1:
        raise ValueError("Mixed contrast, budget or split")
    lookup = {(r["seed"], r["task_id"]): r for r in rows}
    a = np.array([[_latency(lookup[s, t]["baseline_best_ns"]) for t in tasks] for s in seeds])
    b = np.array([[_latency(lookup[s, t]["candidate_best_ns"]) for t in tasks] for s in seeds])
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    # Feasible beats infeasible, neither feasible ties, among both feasible lower wins.
    wins = np.full(a.shape, .5)
    wins[fb & ~fa] = 1.
    wins[fa & ~fb] = 0.
    equal = np.isclose(a[both], b[both], rtol=1e-12, atol=0.)
    wins[both] = np.where(equal, .5, (b[both] < a[both]).astype(float))
    diff = fb.astype(float) - fa.astype(float)
    logs = np.full(a.shape, np.nan)
    logs[both] = np.log(b[both]) - np.log(a[both])
    ratio = float(np.exp(logs[both].mean())) if both.any() else None
    per_seed = [{"seed": s, "win_score": float(wins[i].mean()),
                 "feasibility_difference": float(diff[i].mean()),
                 "both_feasible_count": int(both[i].sum())} for i, s in enumerate(seeds)]
    interval = None
    small = len(seeds) < MIN_SEEDS_FOR_INTERVAL or len(tasks) < MIN_TASKS_FOR_INTERVAL
    if request_intervals and not small:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        win_samples, diff_samples, log_samples = [], [], []
        # Resample seed clusters AND task clusters independently, maintaining
        # pairing across methods and preserving cross-task/seed correlation.
        for _ in range(BOOTSTRAP_REPLICATES):
            si = rng.integers(len(seeds), size=len(seeds))
            ti = rng.integers(len(tasks), size=len(tasks))
            ix = np.ix_(si, ti)
            win_samples.append(float(wins[ix].mean()))
            diff_samples.append(float(diff[ix].mean()))
            sample = logs[ix]
            finite = sample[np.isfinite(sample)]
            if finite.size:
                log_samples.append(float(finite.mean()))
        def ci(values):
            return np.quantile(values, [.025, .975]).tolist()
        interval = {"win_score_95": ci(win_samples),
                    "feasibility_difference_95": ci(diff_samples),
                    "conditional_ratio_95": np.exp(ci(log_samples)).tolist()
                    if len(log_samples) >= .95 * BOOTSTRAP_REPLICATES else None,
                    "conditional_ratio_defined_replicates": len(log_samples),
                    "exploratory_not_simultaneous": True}
    return {"seed_count": len(seeds), "task_count": len(tasks),
            "paired_cells": int(a.size), "candidate_win_score": float(wins.mean()),
            "candidate_strict_wins": int((wins == 1.).sum()),
            "ties": int((wins == .5).sum()), "baseline_strict_wins": int((wins == 0.).sum()),
            "baseline_feasible_fraction": float(fa.mean()), "candidate_feasible_fraction": float(fb.mean()),
            "feasibility_difference": float(diff.mean()),
            "both_feasible_cells": int(both.sum()), "neither_feasible_cells": int((~fa & ~fb).sum()),
            "conditional_geometric_candidate_over_baseline_ratio": ratio,
            "intervals": interval, "per_seed": per_seed,
            "intervals_suppressed_for_small_cohort": bool(request_intervals and small),
            "intervals_requested": bool(request_intervals),
            "statistical_superiority_claimed": False}
