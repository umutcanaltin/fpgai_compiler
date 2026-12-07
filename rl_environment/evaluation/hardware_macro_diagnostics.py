"""Descriptive macro learning curves, only from independently replayed training.

The per-task latency ratios condition on both qualified observations. They
are not heldout performance, nor a population confidence interval.
"""
from math import isfinite, exp, log
from statistics import mean, median
from .hardware_initializer_termination import termination_summary


def episode_diagnostic(job,initial,trial):
    i=trial["episode"];audit=trial["native_audit"];gradient=trial["gradient"]
    if (type(i) is not int or not 0<=i<len(job["schedule"]) or initial["episode"]!=i
            or initial["task_id"]!=trial["task_id"] or trial["task_id"]!=job["schedule"][i]
            or trial["original_native_calls"]!=1 or audit["native_calls_by_audit"]!=0
            or audit["state_sha256"]!=initial["candidate_state_sha256"]
            or audit["evidence"]!="E3-HLS-synthesis-report" or type(audit["qualified"]) is not bool):
        raise ValueError("Macro diagnostic lacks original matched training evidence")
    terms=termination_summary(initial["sampled_source_trace"],initial["max_source_edits"],require_complete=True)
    if initial["initializer_termination"]!=terms:raise ValueError("Macro termination receipt differs")
    reward=trial["reward"];latency=audit["hls_estimated_latency_ns"];clock=initial["requested_clock_ns"]
    if (not isfinite(reward) or not isfinite(clock) or clock<=0 or audit["requested_clock_ns"]!=clock
            or (audit["qualified"] and (latency is None or not isfinite(latency) or latency<=0))
            or (not audit["qualified"] and latency is not None)):
        raise ValueError("Invalid macro reward/latency/clock")
    epochs=gradient["gradient_epochs"]
    if (gradient["algorithm"]!="ppo" or gradient["audited_steps"]!=1
            or gradient["qualified_steps"]!=int(audit["qualified"])
            or gradient["source_state_sha256"]!=[audit["state_sha256"]]
            or gradient["original_native_calls_by_optimizer"]!=0 or not epochs
            or [e["epoch"] for e in epochs]!=list(range(1,len(epochs)+1))
            or gradient["total_optimizer_updates"]!=(i+1)*len(epochs)):
        raise ValueError("Invalid original macro gradient record")
    for e in epochs:
        for key in ("loss","actor_loss","critic_loss","entropy_loss","supervised_feasibility_loss","gradient_norm_before_clip","ppo_clipped_fraction"):
            if not isfinite(e[key]):raise ValueError("Nonfinite original gradient metric")
        if e["gradient_norm_before_clip"]<0 or not 0<=e["ppo_clipped_fraction"]<=1:
            raise ValueError("Invalid gradient norm/clipping fraction")
    return {"job":job["id"],"seed":job["seed"],"representation_variant":job.get("representation_variant","full"),
            "source_family":job.get("source_family"),"episode":i,"task_id":trial["task_id"],
            "state_sha256":audit["state_sha256"],"qualified":audit["qualified"],"qualified_latency_ns":latency,
            "requested_clock_ns":clock,"reward":reward,**terms,
            "gradient_epochs":len(epochs),"mean_loss":mean(e["loss"] for e in epochs),
            "mean_entropy_loss":mean(e["entropy_loss"] for e in epochs),
            "mean_feasibility_loss":mean(e["supervised_feasibility_loss"] for e in epochs),
            "max_gradient_norm_before_clip":max(e["gradient_norm_before_clip"] for e in epochs),
            "mean_ppo_clipped_fraction":mean(e["ppo_clipped_fraction"] for e in epochs)}


def summarize_macro_training(jobs,rows):
    """One complete shuffled pass per registered graph set; no mixed-job pooling."""
    if len({j["id"] for j in jobs})!=len(jobs) or set(r["job"] for r in rows)!={j["id"] for j in jobs}:
        raise ValueError("Incomplete diagnostic jobs")
    summaries=[]
    for job in jobs:
        values=sorted((r for r in rows if r["job"]==job["id"]),key=lambda r:r["episode"])
        if (len(values)!=job["native_calls"] or [r["episode"] for r in values]!=list(range(len(values)))
                or [r["task_id"] for r in values]!=job["schedule"]):
            raise ValueError("Incomplete diagnostic episode schedule")
        ids=set(job["schedule"]);n=len(ids)
        if not n or len(values)%n:raise ValueError("Incomplete shuffled training pass")
        first={r["task_id"]:r for r in values[:n]};seen=set()
        for start in range(0,len(values),n):
            cohort=values[start:start+n]
            if {r["task_id"] for r in cohort}!=ids:raise ValueError("Training pass must visit every registered graph once")
            qualified=[r for r in cohort if r["qualified"]]
            ratios=[log(r["qualified_latency_ns"]/first[r["task_id"]]["qualified_latency_ns"])
                    for r in qualified if first[r["task_id"]]["qualified"]]
            seen.update((r["task_id"],r["state_sha256"]) for r in cohort)
            summaries.append({"job":job["id"],"seed":job["seed"],"representation_variant":job.get("representation_variant","full"),
                "source_family":job.get("source_family"),"training_pass":start//n+1,"cumulative_native_calls":start+n,
                "registered_graphs":n,"qualified_graphs":len(qualified),"qualified_fraction":len(qualified)/n,
                "mean_reward":mean(r["reward"] for r in cohort),
                "median_requested_clock_ns":median(r["requested_clock_ns"] for r in cohort),
                "mean_accepted_architecture_edits":mean(r["accepted_architecture_edits"] for r in cohort),
                "policy_stop_fraction":sum(r["termination"]=="policy_stop" for r in cohort)/n,
                "mean_source_draws":mean(r["recorded_source_draws"] for r in cohort),
                "max_gradient_norm_before_clip":max(r["max_gradient_norm_before_clip"] for r in cohort),
                "mean_ppo_clipped_fraction":mean(r["mean_ppo_clipped_fraction"] for r in cohort),
                "cumulative_unique_task_design_pairs":len(seen),"both_first_and_current_qualified_graphs":len(ratios),
                "geomean_latency_ratio_to_first_pass_if_both_qualified":exp(mean(ratios)) if ratios else None,
                "training_not_heldout_evaluation":True})
    return summaries
