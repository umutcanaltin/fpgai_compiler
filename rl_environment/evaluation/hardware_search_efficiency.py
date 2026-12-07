"""Heldout native-call efficiency, not a proof of global optimality."""
from math import isfinite

TARGET_FACTORS = (1.0, 1.05, 1.1)
EARLY_BUDGETS = (1, 2, 5)


def search_efficiency_contract():
    return {
        "objective": "minimum_qualified_latency_with_fewer_native_evaluations",
        "split": "test",
        "reference": "same_task_seed_cold_search_final_budget_best_qualified_latency",
        "reference_tolerance_factors": list(TARGET_FACTORS),
        "early_budget_calls": list(EARLY_BUDGETS),
        "reference_target_posthoc_read_only_never_policy_feedback": True,
        "unreachable_target": "right_censored_at_registered_budget",
        "missing_feasible_reference": "undefined_target_retained",
        "training_cost_reported_separately": True,
        "global_optimum_known": False,
        "hybrid_policy_handoff_implemented_by_this_report": False,
    }


def _latency(v):
    if v is not None and (type(v) not in (int,float) or not isfinite(v) or v <= 0):
        raise ValueError("Invalid qualified latency")
    return v


def efficiency_rows(rows, *, calls):
    """Derive target-attainment counts from a complete matched budget curve.

    Each call, including an independently audited infeasible call, costs one.
    No unobserved trial or missing target is imputed as success.
    """
    if type(calls) is not int or calls < 1:
        raise ValueError("Positive registered native budget required")
    groups = {}
    for r in rows:
        key = (r["seed"], r["split"], r["task_id"], r["baseline"], r["candidate"])
        groups.setdefault(key, []).append(r)
    result = []
    for key, group in sorted(groups.items()):
        group = sorted(group, key=lambda x:x["budget"])
        if [r["budget"] for r in group] != list(range(1,calls+1)):
            raise ValueError("Missing or repeated matched native budget")
        histories = [[_latency(r[k]) for r in group] for k in ("baseline_best_ns","candidate_best_ns")]
        for values in histories:
            prev = None
            for v in values:
                if prev is not None and (v is None or v > prev):
                    raise ValueError("Best-so-far latency regressed")
                prev = v
        a,b = histories
        for factor in TARGET_FACTORS:
            target = a[-1]*factor if a[-1] is not None else None
            def hit(history):
                return next((i for i,v in enumerate(history,1) if v is not None and v <= target),None) if target is not None else None
            ai,bi = hit(a),hit(b)
            result.append(dict(zip(("seed","split","task_id","baseline","candidate"),key)) | {
                "registered_budget": calls, "target_factor": factor, "target_latency_ns": target,
                "reference_final_latency_ns":a[-1],"candidate_final_latency_ns":b[-1],
                "reference_first_qualified_call":next((i for i,v in enumerate(a,1) if v is not None),None),
                "candidate_first_qualified_call":next((i for i,v in enumerate(b,1) if v is not None),None),
                "reference_calls_to_target":ai,"candidate_calls_to_target":bi,
                "candidate_right_censored": target is not None and bi is None,
                "calls_saved_both_reached":ai-bi if ai is not None and bi is not None else None,
                "candidate_over_reference_final_latency_ratio":b[-1]/a[-1] if a[-1] is not None and b[-1] is not None else None,
                **{f"candidate_target_reached_by_{n}": (bi is not None and bi<=n) if target is not None and n<=calls else None for n in EARLY_BUDGETS},
            })
    return result


def summarize_efficiency(rows, *, expected_seeds, expected_tasks):
    """No available-case cohort claim. Conditional savings are labeled."""
    expected={(s,t) for s in expected_seeds for t in expected_tasks}
    if not expected or len(expected)!=len(expected_seeds)*len(expected_tasks):
        raise ValueError("Unique nonempty registered seed/task cohort required")
    keys=[(r["seed"],r["task_id"]) for r in rows]
    if len(set(keys))!=len(keys) or not set(keys)<=expected:
        raise ValueError("Duplicate or unexpected search efficiency cell")
    if set(keys)!=expected:
        return None
    if len({(r["split"],r["baseline"],r["candidate"],r["target_factor"],r["registered_budget"]) for r in rows})!=1:
        raise ValueError("Mixed search efficiency cohort")
    defined=[r for r in rows if r["target_latency_ns"] is not None]
    reached=[r for r in defined if r["candidate_calls_to_target"] is not None]
    savings=[r["calls_saved_both_reached"] for r in reached]
    n=len(defined)
    return {
        "registered_cells":len(rows), "reference_target_defined_cells":n,
        "reference_target_undefined_cells":len(rows)-n,
        "candidate_target_reached_cells":len(reached),
        "candidate_right_censored_cells":n-len(reached),
        "candidate_target_reach_fraction_given_defined_reference":len(reached)/n if n else None,
        "mean_native_calls_saved_conditional_both_reached":sum(savings)/len(savings) if savings else None,
        "candidate_reached_with_fewer_calls_cells":sum(x>0 for x in savings),
        "candidate_reached_with_equal_calls_cells":sum(x==0 for x in savings),
        "candidate_reached_with_more_calls_cells":sum(x<0 for x in savings),
        **{f"candidate_target_reach_fraction_by_{k}_given_defined_reference":
           sum(r[f"candidate_target_reached_by_{k}"] is True for r in defined)/n if n and k<=rows[0]["registered_budget"] else None for k in EARLY_BUDGETS},
        "conditional_savings_not_unconditional_speedup":True,
    }
