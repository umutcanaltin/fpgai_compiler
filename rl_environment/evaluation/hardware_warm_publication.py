"""Publication data/figures from complete independently audited warm-start trials."""
from math import isfinite
from pathlib import Path


def architecture_row(job,task_id,initial,rows,*,vendor_seconds):
    if len(rows)!=job["calls_per_task"] or not rows or rows[0]["state_sha256"]!=initial["suggested_state_sha256"]:
        raise ValueError("Original initializer and native architecture inventory differ")
    if vendor_seconds is not None and (not isfinite(vendor_seconds) or vendor_seconds<0):
        raise ValueError("Invalid recorded vendor time")
    feasible=[r for r in rows if r["qualified"]]
    best=min(feasible,key=lambda r:(r["qualified_latency_ns"],r["step"])) if feasible else None
    pool=initial.get("source_pool")
    traces=[x["source_edits"] for x in pool["candidates"]] if pool else [initial["source_edits"]]
    source_edits=sum(len(x) for x in traces)
    # Ranks account for visited/no-op proposals before an accepted edit;
    # unrecorded exhausted pools and compiler mask construction are not timed.
    proposal_lower_bound=sum(v["proposal_rank"] for trace in traces for v in trace)
    proposal_lower_bound+=sum(r["proposal"]["proposal_rank"] for r in rows if r["proposal"] is not None)
    a=rows[0];b=best
    return {"seed":job["seed"],"arm":job["arm"],"task_id":task_id,"native_calls":len(rows),
        "qualified_calls":len(feasible),"first_qualified":a["qualified"],"first_latency_ns":a["qualified_latency_ns"],
        "adaptive_clock_only_calls":sum(r["proposal"] is not None and r["proposal"].get("refinement_kind")=="adaptive_clock_only" for r in rows),
        "distinct_architecture_requests":len({r["architecture_without_clock_sha256"] for r in rows}) if all("architecture_without_clock_sha256" in r for r in rows) else None,
        "first_requested_clock_ns":a["requested_clock_ns"],"best_latency_ns":b["qualified_latency_ns"] if b else None,
        "best_call":b["step"]+1 if b else None,"best_requested_clock_ns":b["requested_clock_ns"] if b else None,
        "best_requested_mhz":1000./b["requested_clock_ns"] if b else None,
        "best_hls_cycles":b["native_audit"]["hls_worst_case_cycles"] if b else None,
        "best_resources":b["native_audit"]["original_hls_resource_consumed"] if b else None,
        "initial_requests":initial["suggested_requests"],"initial_source_edits_all_candidates":source_edits,
        "initializer_termination":initial.get("initializer_termination"),
        "recorded_source_proposal_count_lower_bound":proposal_lower_bound,
        "recorded_vendor_seconds":vendor_seconds,"requested_clock_not_routed_fmax":True,
        "vendor_seconds_exclude_source_policy_and_audit":True}


def write_figures(output,equal,extended,*,primary_contrasts,split):
    """Three separate figures; no pooling raw latency across different models."""
    import matplotlib
    matplotlib.use("Agg",force=True)
    import matplotlib.pyplot as plt
    output=Path(output)
    if split not in ("test","validation") or not primary_contrasts:
        raise ValueError("Invalid figure cohort")
    if not output.is_dir():raise ValueError("Report directory must exist")
    primary=[]
    for a,b in primary_contrasts:
        rows=sorted((r for r in equal if (r["baseline"],r["candidate"])==(a,b)),key=lambda r:r["budget"])
        if not rows or [r["budget"] for r in rows]!=list(range(1,len(rows)+1)):
            raise ValueError("Incomplete primary figure curve")
        primary.append((a,b,rows))
    if len({len(x[2]) for x in primary})!=1:raise ValueError("Inconsistent equal budget")
    paths=[]
    def save(fig,name):
        try:
            for ext in ("svg","png"):
                path=output/f"{name}.{ext}"
                if path.exists() or path.is_symlink():raise FileExistsError("Publication figures are create-only")
                fig.savefig(path,dpi=240,bbox_inches="tight")
                paths.append(path.name)
        finally:plt.close(fig)
    def label(a,b):return "Bottleneck" if "bottleneck" in a else "Coordinate"
    fig,ax=plt.subplots(figsize=(6.3,3.8))
    for a,b,rows in primary:
        ax.plot([r["budget"] for r in rows],[r["candidate_win_score"] for r in rows],marker="o",label=label(a,b))
    ax.axhline(.5,linestyle="--",color="0.5",label="Tie score")
    ax.set(xlabel="Native HLS evaluations per network",ylabel="Paired win score (feasibility first)",ylim=(0,1.02),title=f"{split.capitalize()}: learned vs cold start")
    ax.legend(frameon=False);ax.grid(alpha=.2);save(fig,"primary_paired_win_curves")
    fig,ax=plt.subplots(figsize=(6.3,3.8))
    for a,b,rows in primary:
        x=[r["budget"] for r in rows]
        line,=ax.plot(x,[r["candidate_feasible_fraction"] for r in rows],marker="o",label=label(a,b)+" learned")
        ax.plot(x,[r["baseline_feasible_fraction"] for r in rows],linestyle="--",color=line.get_color(),label=label(a,b)+" cold")
    ax.set(xlabel="Native HLS evaluations per network",ylabel="Fraction with a qualified design",ylim=(0,1.02),title=f"{split.capitalize()}: feasibility coverage")
    ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.2);save(fig,"primary_feasibility_curves")
    fig,ax=plt.subplots(figsize=(6.3,3.8))
    for a,b,_ in primary:
        rows=sorted((r for r in extended if (r["baseline"],r["candidate"])==(a,b)),key=lambda r:r["target_factor"])
        if not rows or len({r["reference_budget"] for r in rows})!=1:raise ValueError("Incomplete extended target figure")
        ax.plot([r["target_factor"] for r in rows],[r["candidate_reach_fraction_all_registered"] for r in rows],marker="o",
                label=label(a,b)+f" ({rows[0]['candidate_budget']} vs {rows[0]['reference_budget']} calls)")
    ax.set(xlabel="Tolerance × cold final qualified latency",ylabel="Target reached / all registered pairs",ylim=(0,1.02),title=f"{split.capitalize()}: extended cold-search target")
    ax.legend(frameon=False);ax.grid(alpha=.2);save(fig,"extended_target_attainment")
    return paths
