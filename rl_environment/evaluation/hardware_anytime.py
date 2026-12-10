"""Secondary matched anytime diagnostics; no extra native calls or reward changes."""
from math import isfinite, isclose, fsum

def anytime_contract():
    return {"scope":"complete_registered_seed_task_curves",
            "budgets":"every_equal_native_call_prefix",
            "win_score":"feasible_beats_infeasible_then_lower_latency_neither_ties",
            "aggregation":"equal_weight_per_call_within_cell_then_equal_weight_per_cell",
            "first_feasible_unobserved":"right_censored_at_registered_budget",
            "additional_native_calls":0,"primary_endpoint_changed":False}

def anytime_rows(rows, *, calls):
    if type(calls) is not int or calls < 1:
        raise ValueError("Positive registered native budget required")
    groups={}
    fields=("seed","split","task_id","baseline","candidate")
    for row in rows:
        groups.setdefault(tuple(row[k] for k in fields),[]).append(row)
    result=[]
    for key, group in sorted(groups.items()):
        group=sorted(group,key=lambda r:r["budget"])
        if any(type(r["budget"]) is not int for r in group) or [r["budget"] for r in group]!=list(range(1,calls+1)):
            raise ValueError("Incomplete or duplicated anytime budget curve")
        histories=[]
        for field in ("baseline_best_ns","candidate_best_ns"):
            values=[r[field] for r in group]
            prior=None
            for value in values:
                if value is not None and (type(value) not in (int,float) or not isfinite(value) or value<=0):
                    raise ValueError("Invalid qualified latency")
                if prior is not None and (value is None or value>prior):
                    raise ValueError("Best-so-far latency regressed")
                prior=value
            histories.append(values)
        a,b=histories
        def first(xs):
            return next((i for i,v in enumerate(xs,1) if v is not None),None)
        def win(x,y):
            if x is None:return .5 if y is None else 1.
            if y is None:return 0.
            return .5 if isclose(x,y,rel_tol=1e-12,abs_tol=0.) else float(y<x)
        af,bf=first(a),first(b)
        result.append(dict(zip(fields,key)) | {
            "registered_budget":calls,
            "candidate_anytime_win_score":fsum(win(x,y) for x,y in zip(a,b))/calls,
            "baseline_feasible_prefix_fraction":sum(v is not None for v in a)/calls,
            "candidate_feasible_prefix_fraction":sum(v is not None for v in b)/calls,
            "baseline_first_feasible_call":af,"candidate_first_feasible_call":bf,
            "baseline_right_censored":af is None,"candidate_right_censored":bf is None,
        })
    return result

def summarize_anytime(rows, *, expected_seeds, expected_tasks):
    seeds,tasks=list(expected_seeds),list(expected_tasks)
    expected={(s,t) for s in seeds for t in tasks}
    if not expected or len(expected)!=len(seeds)*len(tasks):
        raise ValueError("Unique nonempty registered seed/task cohort required")
    actual=[(r["seed"],r["task_id"]) for r in rows]
    if len(set(actual))!=len(actual) or not set(actual)<=expected:
        raise ValueError("Duplicate or unexpected anytime cell")
    if set(actual)!=expected:return None
    if len({(r["split"],r["baseline"],r["candidate"],r["registered_budget"]) for r in rows})!=1:
        raise ValueError("Mixed anytime cohort")
    n=len(rows)
    def mean(k):return fsum(r[k] for r in rows)/n
    a,b=mean("baseline_feasible_prefix_fraction"),mean("candidate_feasible_prefix_fraction")
    return {"registered_cells":n,"registered_budget":rows[0]["registered_budget"],
            "candidate_anytime_win_score":mean("candidate_anytime_win_score"),
            "baseline_feasible_prefix_fraction":a,"candidate_feasible_prefix_fraction":b,
            "feasible_prefix_fraction_difference":b-a,
            "baseline_censored_cells":sum(r["baseline_right_censored"] for r in rows),
            "candidate_censored_cells":sum(r["candidate_right_censored"] for r in rows),
            "descriptive_secondary_only":True,"statistical_superiority_claimed":False}
