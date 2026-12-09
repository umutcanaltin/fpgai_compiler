"""Matched HLS cycle/clock decomposition; descriptive, not causal."""
from math import isfinite,isclose,log,exp,fsum

def _best(rows,budget):
    if type(budget) is not int or budget<1 or len(rows)<budget:raise ValueError("Incomplete original budget")
    prefix=rows[:budget]
    if [r["step"] for r in prefix]!=list(range(budget)):raise ValueError("Original prefix order differs")
    for r in prefix:
        q=r["qualified"];v=r["qualified_latency_ns"]
        if type(q) is not bool or (q and (type(v) not in (int,float) or not isfinite(v) or v<=0)) or (not q and v is not None):
            raise ValueError("Original qualification/latency mismatch")
    selected=min((r for r in prefix if r["qualified"]),key=lambda r:(r["qualified_latency_ns"],r["step"]),default=None)
    if selected is None:return None,None,None
    audit=selected["native_audit"] if "native_audit" in selected else selected["original_audit"]
    cycles=audit["hls_worst_case_cycles"] if "hls_worst_case_cycles" in audit else audit["raw_hls_worst_case_cycles"]
    period=selected["requested_clock_ns"];lat=selected["qualified_latency_ns"]
    if (type(cycles) is not int or cycles<1 or type(period) not in (int,float) or not isfinite(period) or period<=0
            or audit["requested_clock_ns"]!=period or not isclose(lat,cycles*period,rel_tol=1e-10,abs_tol=1e-8)):
        raise ValueError("Original qualified cycles/period do not reproduce HLS latency")
    return cycles,period,lat

def decompose_pair(a,b,*,seed,task_id,baseline,candidate,budget,cohort):
    if any(r["task_id"]!=task_id for r in a[:budget]+b[:budget]):raise ValueError("Original pair task differs")
    ac,ap,al=_best(a,budget);bc,bp,bl=_best(b,budget)
    both=al is not None and bl is not None
    x=log(bc/ac) if both else None;y=log(bp/ap) if both else None;z=log(bl/al) if both else None
    if both and not isclose(x+y,z,abs_tol=1e-10):raise ValueError("Invalid log latency decomposition")
    return {"seed":seed,"task_id":task_id,"baseline":baseline,"candidate":candidate,"budget":budget,"cohort":cohort,
            "baseline_cycles":ac,"baseline_requested_period_ns":ap,"baseline_latency_ns":al,
            "candidate_cycles":bc,"candidate_requested_period_ns":bp,"candidate_latency_ns":bl,
            "both_qualified":both,"log_cycle_ratio":x,"log_period_ratio":y,"log_latency_ratio":z}

def summarize_decomposition(rows,*,seeds,cohorts):
    groups=sorted({(r["baseline"],r["candidate"],r["budget"],r["cohort"]) for r in rows})
    out=[]
    for a,b,n,cohort in groups:
        group=[r for r in rows if (r["baseline"],r["candidate"],r["budget"],r["cohort"])==(a,b,n,cohort)]
        expected={(s,t) for s in seeds for t in cohorts[cohort]}
        actual={(r["seed"],r["task_id"]) for r in group}
        if not expected or actual!=expected or len(group)!=len(actual):raise ValueError("Incomplete decomposition cohort")
        good=[r for r in group if r["both_qualified"]]
        def mean(k):return fsum(r[k] for r in good)/len(good) if good else None
        x,y,z=(mean(k) for k in ("log_cycle_ratio","log_period_ratio","log_latency_ratio"))
        out.append({"baseline":a,"candidate":b,"budget":n,"cohort":cohort,"registered_pairs":len(group),
                    "both_qualified_pairs":len(good),"baseline_only_qualified":sum(r["baseline_latency_ns"] is not None and r["candidate_latency_ns"] is None for r in group),
                    "candidate_only_qualified":sum(r["candidate_latency_ns"] is not None and r["baseline_latency_ns"] is None for r in group),
                    "neither_qualified":sum(r["baseline_latency_ns"] is None and r["candidate_latency_ns"] is None for r in group),
                    "geometric_cycle_ratio":exp(x) if x is not None else None,"geometric_requested_period_ratio":exp(y) if y is not None else None,
                    "geometric_latency_ratio":exp(z) if z is not None else None,"mean_log_cycle_ratio":x,"mean_log_period_ratio":y,
                    "mean_log_latency_ratio":z,"descriptive_not_causal":True,"routed_frequency_or_board_latency_measured":False})
    return out
