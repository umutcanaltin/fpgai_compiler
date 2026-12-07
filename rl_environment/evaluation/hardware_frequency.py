"""Audited requested-clock endpoints; no measured routed Fmax."""
from math import isfinite
from ..clock_actions import normalize_clock_period_ns, CLOCK_MIN_NS, CLOCK_MAX_NS
from .hardware_statistics import summarize_budget, paired_budget_rows
from .hardware_followup_selection import ROUTED_PERIOD_FACTORS


def frequency_contract():
    return {"period_bounds_ns":[CLOCK_MIN_NS,CLOCK_MAX_NS],"native_period_resolution_ns":.01,
            "search_ceiling_mhz":1000./CLOCK_MIN_NS,
            "primary_endpoint":"final_budget_feasibility_first_shortest_qualified_requested_period",
            "secondary_endpoint":"latency_of_selected_fastest_clock_design",
            "clock_is_requested_not_routed_fmax":True,"global_maximum_proven":False,
            "separate_routed_followup_period_factors":list(ROUTED_PERIOD_FACTORS),
            "routed_followup_fixed_selected_rtl":True}


def period_trials(rows):
    if not rows:raise ValueError("Missing complete original trial sequence")
    selected=None
    out=[]
    for i,r in enumerate(rows):
        if r["step"]!=i or type(r["qualified"]) is not bool:
            raise ValueError("Original clock trial sequence or qualification differs")
        t=r["requested_clock_ns"]
        if type(t) not in (int,float) or normalize_clock_period_ns(t,decimals=2)!=t:
            raise ValueError("Invalid original requested clock period")
        latency=r["qualified_latency_ns"]
        if r["qualified"]:
            if type(latency) not in (int,float) or not isfinite(latency) or latency<=0:
                raise ValueError("Qualified clock lacks original latency")
            if selected is None or (t,latency,i)<selected:
                selected=(t,latency,i)
        elif latency is not None:
            raise ValueError("Unqualified clock cannot have qualified latency")
        best=selected[0] if selected else None
        out.append({"qualified":r["qualified"],"qualified_latency_ns":float(t) if r["qualified"] else None,
                    "best_qualified_latency_ns":best,"best_qualified_requested_clock_ns":best,
                    "best_qualified_requested_frequency_mhz":1000./best if best is not None else None,
                    "selected_clock_design_latency_ns":selected[1] if selected else None,
                    "selected_step":selected[2] if selected else None,
                    "search_ceiling_reached":best==CLOCK_MIN_NS})
    return out


def paired_frequency_rows(a,b,*,seed,split,baseline,candidate,calls):
    pa={k:period_trials(v) for k,v in a.items()}
    pb={k:period_trials(v) for k,v in b.items()}
    rows=paired_budget_rows(pa,pb,seed=seed,split=split,baseline_label=baseline,
                            candidate_label=candidate,calls=calls)
    for row in rows:
        t=row["task_id"];i=row["budget"]-1
        for label,seq in (("baseline",pa[t]),("candidate",pb[t])):
            v=seq[i]
            row[label+"_best_period_ns"]=row.pop(label+"_best_ns")
            row[label+"_best_frequency_mhz"]=v["best_qualified_requested_frequency_mhz"]
            row[label+"_selected_design_latency_ns"]=v["selected_clock_design_latency_ns"]
            row[label+"_search_ceiling_reached"]=v["search_ceiling_reached"]
    return rows


def summarize_frequency(rows,*,seeds,tasks,intervals=False):
    adapted=[{**r,"baseline_best_ns":r["baseline_best_period_ns"],
               "candidate_best_ns":r["candidate_best_period_ns"]} for r in rows]
    stats=summarize_budget(adapted,expected_seeds=seeds,expected_tasks=tasks,request_intervals=intervals)
    if stats is None:return None
    ratio=stats.pop("conditional_geometric_candidate_over_baseline_ratio")
    stats["conditional_geometric_candidate_over_baseline_period_ratio"]=ratio
    stats["conditional_geometric_candidate_over_baseline_frequency_ratio"]=1./ratio if ratio is not None else None
    if stats["intervals"] is not None:
        ci=stats["intervals"].pop("conditional_ratio_95")
        stats["intervals"]["conditional_period_ratio_95"]=ci
        stats["intervals"]["conditional_frequency_ratio_95"]=[1./ci[1],1./ci[0]] if ci is not None else None
    stats["baseline_search_ceiling_cells"]=sum(r["baseline_search_ceiling_reached"] for r in rows)
    stats["candidate_search_ceiling_cells"]=sum(r["candidate_search_ceiling_reached"] for r in rows)
    return stats
