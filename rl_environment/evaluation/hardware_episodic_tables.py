"""Paper tables from independently audited complete native episodes only.

The first occurrence of the best observed objective is hindsight, not an
online stopping rule or a certified global optimum. Never count source-only
proposals as HLS trials or pool absolute latency across different graphs.
"""
from math import isfinite
from statistics import mean, median


def _number(value):
    return type(value) in (int,float) and isfinite(value)


def episode_tables(job, episodes, trials, *, allow_completed_prefix=False):
    """Return one row per episode and one per native step, preserving censoring."""
    p=job["plan"]
    n=p["original_vitis_calls_per_episode"]
    total=p["episodes"]
    if (type(allow_completed_prefix) is not bool or not 1<=len(episodes)<=total
            or (not allow_completed_prefix and len(episodes)!=total)
            or len(trials)!=n*len(episodes)):
        raise ValueError("Incomplete audited episode table cohort")
    if type(n) is not int or n<1:
        raise ValueError("Invalid native budget")
    mode=p["reward_mode"]
    if mode not in ("best_improvement","dense_latency","dense_frequency"):
        raise ValueError("Unknown recorded objective")
    frequency=mode=="dense_frequency"
    prefix={"job":job["id"],"method":p["method"],"seed":p["seed"],
            "split":p["split"],"clock_regime":p["clock_regime"],
            "reward_mode":mode,"reward_reference_ns":p["reward_reference_ns"],
            "objective":"qualified_requested_period_ns" if frequency else "qualified_hls_latency_ns",
            "message_passing":p["message_passing"],"trial_history":p["trial_history"],
            "contract_features":p["contract_features"],"native_budget_per_episode":n,
            "registered_episodes":total,"completed_episodes_in_export":len(episodes),
            "complete_registered_job":len(episodes)==total}
    rows,steps=[],[]
    for i,e in enumerate(episodes):
        group=trials[i*n:(i+1)*n]
        task=p["schedule"][i]
        if e["episode"]!=i or e["task_id"]!=task or e["native_calls"]!=n:
            raise ValueError("Original episode schedule differs")
        best=None; best_call=None; first=None; rewards=[]; best_trial=None
        base={**prefix,"episode":i+1,"task_id":task,
              "initial_state_sha256":e["initial_state_sha256"]}
        for j,t in enumerate(group,1):
            if (t["episode"],t["step"],t["task_id"])!=(i,j-1,task):
                raise ValueError("Original step schedule differs")
            r=t["reward"]
            q=t["qualified"]
            if not _number(r) or type(q) is not bool:
                raise ValueError("Invalid audited reward or qualification")
            value=t["requested_clock_ns"] if frequency and q else t["qualified_latency_ns"]
            if (q and (not _number(value) or value<=0)) or (not q and value is not None):
                raise ValueError("Invalid qualified objective")
            if q:
                if first is None:first=j
                if best is None or value<best:best=value;best_call=j;best_trial=t
            rewards.append(float(r))
            steps.append({**base,"native_call_within_episode":j,
                "cumulative_native_calls":i*n+j,"step_reward":r,
                "partial_episode_return":sum(rewards),"qualified":q,
                "qualified_objective_ns":value,"best_observed_objective_ns":best,
                "requested_clock_ns":t["requested_clock_ns"],
                "qualified_latency_ns":t["qualified_latency_ns"],
                "native_state_sha256":t["native_state_sha256"],
                "source_action":t.get("source_action"),
                "native_case":t.get("native_case"),
                "rejected_source_proposals":t.get("rejected_source_proposals_before_native")})
        if not _number(e["reward_sum"]) or abs(sum(rewards)-e["reward_sum"])>1e-10:
            raise ValueError("Original episodic return differs")
        qualified=sum(t["qualified"] for t in group)
        if qualified!=e["qualified_calls"]:
            raise ValueError("Original episode qualification counts differ")
        gradient=e.get("gradient_receipt") or {}
        epochs=gradient.get("gradient_epochs") or []
        last=epochs[-1] if epochs else {}
        rows.append({**base,"cumulative_native_calls":(i+1)*n,
            "episode_return":e["reward_sum"],"mean_step_reward":e["reward_sum"]/n,
            "discounted_first_return":gradient.get("discounted_first_return"),
            "qualified_calls":qualified,"qualified_fraction":qualified/n,
            "first_qualified_call":first,"first_best_observed_call":best_call,
            "best_observed_objective_ns":best,
            "best_observed_state_sha256":best_trial["native_state_sha256"] if best_trial else None,
            "best_observed_case":best_trial.get("native_case") if best_trial else None,
            "best_observed_requested_clock_ns":best_trial.get("requested_clock_ns") if best_trial else None,
            "no_feasible_design_censored":first is None,
            "best_observed_requested_mhz":1000/best if frequency and best is not None else None,
            "best_qualified_latency_ns":e["best_qualified_latency_ns"],
            "optimizer_updates":gradient.get("total_optimizer_updates"),
            "loss":last.get("loss"),"actor_loss":last.get("actor_loss"),
            "critic_loss":last.get("critic_loss"),
            "feasibility_loss":last.get("supervised_feasibility_loss"),
            "gradient_norm":last.get("gradient_norm_before_clip"),
            "best_call_is_hindsight_not_online_stop":True})
    for i,r in enumerate(rows):
        window=rows[max(0,i-99):i+1]
        r["rolling_100_episode_return"]=mean(x["episode_return"] for x in window)
        r["rolling_100_qualified_fraction"]=mean(x["qualified_fraction"] for x in window)
    return rows,steps


def window_tables(rows, *, size=100):
    """Non-overlapping per-job blocks; no pseudo-replication across tasks."""
    if type(size) is not int or size<1:raise ValueError("Invalid block size")
    groups={}
    for row in rows:groups.setdefault(row["job"],[]).append(row)
    result=[]
    for job,group in sorted(groups.items()):
        group.sort(key=lambda r:r["episode"])
        if [r["episode"] for r in group]!=list(range(1,len(group)+1)):
            raise ValueError("Missing or repeated episode")
        for start in range(0,len(group),size):
            block=group[start:start+size]
            if any(r["split"]!=block[0]["split"] or r["reward_mode"]!=block[0]["reward_mode"] for r in block):
                raise ValueError("Mixed training cohort")
            first=[r["first_qualified_call"] for r in block if r["first_qualified_call"] is not None]
            best=[r["first_best_observed_call"] for r in block if r["first_best_observed_call"] is not None]
            result.append({k:block[0][k] for k in ("job","seed","method","split","clock_regime","reward_mode","reward_reference_ns","objective")} | {
                "episode_start":block[0]["episode"],"episode_end":block[-1]["episode"],
                "episode_count":len(block),"complete_block":len(block)==size,
                "unique_networks":len({r["task_id"] for r in block}),
                "mean_episode_return":mean(r["episode_return"] for r in block),
                "median_episode_return":median(r["episode_return"] for r in block),
                "mean_qualified_fraction":mean(r["qualified_fraction"] for r in block),
                "no_feasible_episode_count":len(block)-len(first),
                "median_first_qualified_call_conditional":median(first) if first else None,
                "median_first_best_observed_call_conditional":median(best) if best else None,
                "cumulative_native_calls":block[-1]["cumulative_native_calls"],
                "absolute_latency_not_pooled":True})
    return result
