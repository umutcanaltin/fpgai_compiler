"""Asymmetric native-budget target attainment and conservative cost accounting."""
from math import ceil, isfinite
from .hardware_search_efficiency import TARGET_FACTORS


def _curve(rows,calls):
    if len(rows)!=calls or not calls:raise ValueError("Incomplete original native budget")
    best=None;out=[]
    for i,r in enumerate(rows):
        if type(r["qualified"]) is not bool:raise ValueError("Invalid qualification")
        v=r["qualified_latency_ns"]
        if r["qualified"]:
            if type(v) not in (int,float) or not isfinite(v) or v<=0:raise ValueError("Invalid qualified latency")
            best=v if best is None else min(best,v)
        elif v is not None:raise ValueError("Infeasible trial has qualified latency")
        if r["best_qualified_latency_ns"]!=best:raise ValueError("Original best latency disagrees")
        if r.get("step",i)!=i:raise ValueError("Original trial order disagrees")
        out.append(best)
    return out


def extended_efficiency_rows(a,b,*,seed,split,baseline,candidate,baseline_calls,candidate_calls):
    if type(baseline_calls) is not int or type(candidate_calls) is not int or not 1<=candidate_calls<baseline_calls:
        raise ValueError("Extended reference must have strictly longer native budget")
    if set(a)!=set(b) or not a:raise ValueError("Unmatched task cohort")
    rows=[]
    for task in sorted(a):
        left,right=_curve(a[task],baseline_calls),_curve(b[task],candidate_calls)
        for f in TARGET_FACTORS:
            target=left[-1]*f if left[-1] is not None else None
            def hit(seq):
                return next((i for i,v in enumerate(seq,1) if v is not None and v<=target),None) if target is not None else None
            ah,bh=hit(left),hit(right)
            rows.append({"seed":seed,"split":split,"task_id":task,"baseline":baseline,"candidate":candidate,
                "reference_budget":baseline_calls,"candidate_budget":candidate_calls,"target_factor":f,"target_latency_ns":target,
                "reference_final_ns":left[-1],"candidate_final_ns":right[-1],
                "reference_calls_to_target":ah,"candidate_calls_to_target":bh,
                "candidate_right_censored":target is not None and bh is None,
                "calls_saved_both_reached":ah-bh if ah is not None and bh is not None else None,
                "candidate_first_latency_ns":right[0],
                "candidate_final_over_reference_final_ratio":right[-1]/left[-1] if right[-1] is not None and left[-1] is not None else None})
    return rows


def _complete(rows,seeds,tasks):
    expected={(s,t) for s in seeds for t in tasks}
    keys=[(r["seed"],r["task_id"]) for r in rows]
    if not expected or len(expected)!=len(seeds)*len(tasks) or len(set(keys))!=len(keys) or set(keys)!=expected:
        raise ValueError("Incomplete, duplicated or unexpected seed/task rectangle")
    if len({(r["split"],r["baseline"],r["candidate"],r["target_factor"],r["reference_budget"],r["candidate_budget"]) for r in rows})!=1:
        raise ValueError("Mixed extended efficiency cohort")


def summarize_extended_efficiency(rows,*,expected_seeds,expected_tasks):
    _complete(rows,expected_seeds,expected_tasks)
    defined=[r for r in rows if r["target_latency_ns"] is not None]
    reached=[r for r in defined if r["candidate_calls_to_target"] is not None]
    savings=[r["calls_saved_both_reached"] for r in reached]
    n=len(defined)
    return {"reference_budget":rows[0]["reference_budget"],"candidate_budget":rows[0]["candidate_budget"],
        "registered_cells":len(rows),"undefined_reference_cells":len(rows)-n,"candidate_reached_cells":len(reached),
        "candidate_censored_cells":n-len(reached),"candidate_reach_fraction_all_registered":len(reached)/len(rows),
        "candidate_reach_fraction_defined_reference":len(reached)/n if n else None,
        "candidate_first_call_reach_fraction_defined_reference":sum(r["candidate_calls_to_target"]==1 for r in reached)/n if n else None,
        "conditional_mean_native_calls_saved":sum(savings)/len(savings) if savings else None,
        "conditional_not_unconditional_speedup":True}


def amortization_rows(rows,training_costs,*,expected_seeds,expected_tasks):
    """Per frozen model/seed break-even only if ALL target pairs succeeded.

    No pooling five independently trained policies as one deployment cost.
    Vendor seconds are reported as training cost, not end-to-end speedup.
    A first-hit stopping rule uses a retrospective target; it is not an
    operational stopping oracle.
    """
    lookup={(r["seed"],r["kind"]):r for r in training_costs}
    if len(lookup)!=len(training_costs):raise ValueError("Duplicate training cost")
    result=[]
    for baseline,candidate,factor in sorted({(r["baseline"],r["candidate"],r["target_factor"]) for r in rows}):
        kind=("macro" if candidate.startswith("macro_trained_") else "incremental" if candidate.startswith("trained_")
              else "supervised_shared_macro_labels" if candidate=="surrogate_init_search"
              else "macro_no_message_passing" if candidate=="macro_no_message_passing_search"
              else "macro_no_contract_features" if candidate=="macro_no_contract_features_search" else None)
        if kind is None:continue
        matched=[r for r in rows if (r["baseline"],r["candidate"],r["target_factor"])==(baseline,candidate,factor)]
        _complete(matched,expected_seeds,expected_tasks)
        for seed in expected_seeds:
            cohort=[r for r in matched if r["seed"]==seed]
            cost=lookup[seed,kind]
            count=cost["native_calls"]
            if type(count) is not int or count<=0:raise ValueError("Invalid training native cost")
            success=all(r["calls_saved_both_reached"] is not None for r in cohort)
            mean=sum(r["calls_saved_both_reached"] for r in cohort)/len(cohort) if success else None
            result.append({"seed":seed,"baseline":baseline,"candidate":candidate,"target_factor":factor,
                "training_native_calls":count,"training_vendor_seconds":cost.get("vendor_seconds"),
                "heldout_tasks":len(cohort),"all_targets_reached":success,
                "mean_calls_saved_if_all_reached":mean,
                "break_even_networks_at_observed_mean":ceil(count/mean) if mean is not None and mean>0 else None,
                "break_even_is_retrospective_not_guaranteed":True,
                "end_to_end_wall_time_break_even_claimed":False})
    return result
