"""Outcome-independent follow-up cohorts and feasible HLS case selection."""
from math import isfinite


def followup_contract(tasks, *, seeds, families, strata, application_tasks, profile, reward_mode="dense_latency"):
    cells={}
    for task in sorted(tasks,key=lambda t:t.id):
        if task.split=="test" and task.id not in application_tasks:
            cells.setdefault((families[task.id],strata[task.id]),task.id)
    ids=[cells[k] for k in sorted(cells)] if profile=="full" else []
    return {"enabled_for_full_profile":profile=="full",
            "reference_task_ids":sorted(t.id for t in tasks if t.split=="test") if profile=="full" else [],
            "reference_calls_per_task":1,"reference_excluded_from_learning_budget":True,
            "physical_task_ids":ids,"physical_seed":min(seeds),
            "physical_methods":["random","untrained_gnn","ppo"],
            "physical_selection":("minimum_qualified_requested_clock_then_latency_then_earliest_trial"
                                  if reward_mode=="dense_frequency" else "minimum_qualified_hls_estimated_latency_then_earliest_trial"),
            "missing_qualified_case":"retain_missing_no_replacement",
            "physical_max_vivado_calls":3*len(ids),"native_physical_calls_in_main_budget":False,
            "physical_clock":"original_selected_case_requested_clock",
            "physical_mode":"out_of_context_no_board_deployment"}


def select_trial(rows, *, frequency=False):
    if not rows:
        raise ValueError("Missing complete original task episode")
    for row in rows:
        if type(row["qualified"]) is not bool:
            raise ValueError("Invalid trial qualification")
        latency=row["qualified_latency_ns"]
        if row["qualified"]:
            if type(latency) not in (int,float) or not isfinite(latency) or latency<=0:
                raise ValueError("Invalid qualified latency")
        elif latency is not None:
            raise ValueError("Infeasible trial has qualified latency")
    feasible=[r for r in rows if r["qualified"]]
    if frequency:
        for r in feasible:
            period=r["requested_clock_ns"]
            if type(period) not in (int,float) or not isfinite(period) or period<=0:
                raise ValueError("Missing qualified original requested period")
        return min(feasible,key=lambda r:(r["requested_clock_ns"],r["qualified_latency_ns"],r["step"])) if feasible else None
    return min(feasible,key=lambda r:(r["qualified_latency_ns"],r["step"])) if feasible else None
