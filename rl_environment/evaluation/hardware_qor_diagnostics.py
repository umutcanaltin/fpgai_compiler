"""Secondary frozen QoR diagnostics using only already evaluated pool designs."""
from math import isfinite,log,fsum,isclose

def pool_diagnostics(random_pool,ranked_pool,random_trial,ranked_trial,*,seed,task_id,reference_ns):
    """Two original observations per cell, never label the unevaluated pool."""
    if not isfinite(reference_ns) or reference_ns<=0:raise ValueError("Invalid QoR reference")
    a,b=random_pool["candidates"],ranked_pool["candidates"]
    if (len(a)!=8 or len(b)!=8 or random_pool["pool_seed"]!=ranked_pool["pool_seed"]
            or random_pool["selected_index"]!=0 or
            [(x["state_sha256"],x["source_edits"]) for x in a]!=[(x["state_sha256"],x["source_edits"]) for x in b]):
        raise ValueError("Original candidate pool mismatch")
    for x in b:
        p=x["prediction"]
        if (p["prediction_not_native_evidence"] is not True
                or not all(type(p[k]) in (int,float) and isfinite(p[k]) for k in
                           ("predicted_feasible_probability","predicted_log_latency_over_reference","ranking_utility"))
                or not 0<=p["predicted_feasible_probability"]<=1 or not 0<=p["ranking_utility"]<=1):
            raise ValueError("Invalid frozen QoR prediction")
    chosen=max(range(len(b)),key=lambda i:(b[i]["prediction"]["ranking_utility"],-i))
    if chosen!=ranked_pool["selected_index"]:raise ValueError("Original frozen ranking differs")
    rows=[]
    for arm,index,trial in (("random_pool",0,random_trial),("surrogate_selected",chosen,ranked_trial)):
        x=b[index];pred=x["prediction"];q=trial["qualified"];lat=trial["qualified_latency_ns"]
        if (trial["step"]!=0 or trial["task_id"]!=task_id or trial["state_sha256"]!=x["state_sha256"]
                or type(q) is not bool or (q and (type(lat) not in (int,float) or not isfinite(lat) or lat<=0))
                or (not q and lat is not None)):
            raise ValueError("Original first native observation differs")
        target=log(lat/reference_ns) if q else None
        rows.append({"seed":seed,"task_id":task_id,"arm":arm,"pool_index":index,
                     "state_sha256":x["state_sha256"],"same_state_as_other_arm":b[0]["state_sha256"]==b[chosen]["state_sha256"],
                     **pred,"qualified":q,"qualified_latency_ns":lat,"observed_log_latency_over_reference":target,
                     "brier_error":(pred["predicted_feasible_probability"]-int(q))**2,
                     "absolute_log_latency_error":abs(pred["predicted_log_latency_over_reference"]-target) if q else None})
    return rows

def summarize_diagnostics(rows,*,seeds,tasks):
    expected={(s,t,a) for s in seeds for t in tasks for a in ("random_pool","surrogate_selected")}
    indexed={(r["seed"],r["task_id"],r["arm"]):r for r in rows}
    if not expected or len(indexed)!=len(rows) or set(indexed)!=expected:raise ValueError("Incomplete frozen QoR diagnostic cohort")
    metrics=[];bins=[]
    for arm in ("random_pool","surrogate_selected"):
        cohort=[indexed[s,t,arm] for s in sorted(seeds) for t in sorted(tasks)]
        qualified=[r for r in cohort if r["qualified"]];n=len(cohort)
        metrics.append({"arm":arm,"registered_seed_task_cells":n,"qualified_cells":len(qualified),
                        "brier_score":fsum(r["brier_error"] for r in cohort)/n,
                        "conditional_log_latency_mae":fsum(r["absolute_log_latency_error"] for r in qualified)/len(qualified) if qualified else None,
                        "mean_predicted_feasibility":fsum(r["predicted_feasible_probability"] for r in cohort)/n,
                        "observed_feasible_fraction":len(qualified)/n})
        for i in range(5):
            subset=[r for r in cohort if min(4,int(r["predicted_feasible_probability"]*5))==i]
            bins.append({"arm":arm,"bin_lower":i/5,"bin_upper":(i+1)/5,"count":len(subset),
                         "mean_probability":fsum(r["predicted_feasible_probability"] for r in subset)/len(subset) if subset else None,
                         "observed_feasible_fraction":sum(r["qualified"] for r in subset)/len(subset) if subset else None})
    pairs=[];same=0
    for s in sorted(seeds):
        for t in sorted(tasks):
            a,b=(indexed[s,t,arm] for arm in ("random_pool","surrogate_selected"))
            if a["state_sha256"]==b["state_sha256"]:
                same+=1;continue
            if not (a["qualified"] and b["qualified"]):continue
            x=a["predicted_log_latency_over_reference"]-b["predicted_log_latency_over_reference"]
            y=a["observed_log_latency_over_reference"]-b["observed_log_latency_over_reference"]
            pairs.append(.5 if isclose(x,0.,abs_tol=1e-12) or isclose(y,0.,abs_tol=1e-12) else float(x*y>0))
    return {"arm_metrics":metrics,"calibration_bins":bins,"same_state_pairs_excluded_from_ranking":same,
            "both_qualified_distinct_pairs":len(pairs),"conditional_pairwise_latency_concordance":fsum(pairs)/len(pairs) if pairs else None,
            "descriptive_only":True,"random_arm_not_selected_by_surrogate":True,
            "ranked_arm_selection_conditioned":True,"no_unevaluated_candidate_labels":True,"native_calls_by_diagnostics":0}
