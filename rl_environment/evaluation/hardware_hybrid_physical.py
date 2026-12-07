"""Prospective hybrid physical cohort and original HLS selection."""
from .hardware_followup_selection import select_trial
from ..clock_actions import normalize_clock_period_ns,CLOCK_MIN_NS,CLOCK_MAX_NS

ARMS=(("cold_search_equal","cold_search",False),("cold_search_extended","cold_search",True),
      ("cold_bottleneck_equal","cold_bottleneck",False),("cold_bottleneck_extended","cold_bottleneck",True),
      ("macro_trained_init_search","macro_trained_init_search",False),
      ("macro_trained_init_bottleneck","macro_trained_init_bottleneck",False),
      ("surrogate_init_search","surrogate_init_search",False))
PERIOD_FACTORS=(.9,1.,1.1)


def hybrid_physical_contract(tasks,*,seeds,families,strata,application_tasks,profile,warm):
    enabled=warm["enabled"]
    split=warm["split"]
    cells={}
    for task in sorted(tasks,key=lambda t:t.id):
        if enabled and task.split==split and task.id not in application_tasks:
            cells.setdefault((families[task.id],strata[task.id]),task.id)
    ids=[cells[k] for k in sorted(cells)]
    # Smoke exercises all selected methods on one fixed validation graph.
    if profile=="smoke":ids=ids[:1]
    apps=sorted(t.id for t in tasks if enabled and profile=="full" and t.split==split and t.id in application_tasks)
    return {"enabled":enabled,"split":split,"task_ids":ids+apps,"primary_task_ids":ids,
            "secondary_application_task_ids":apps,"seed":min(seeds),
            "arms":[{"method":a,"arm":b,"extended":e} for a,b,e in ARMS],
            "equal_budget":warm["calls_per_task"],"long_budget":warm["extended_cold_calls_per_task"],
            "period_factors":list(PERIOD_FACTORS),"max_vivado_calls":(len(ids)+len(apps))*len(ARMS)*len(PERIOD_FACTORS),
            "selection":"minimum_qualified_hls_latency_then_earliest_trial",
            "source":"same_original_HLS_RTL_no_resynthesis","no_replacement":True,
            "full_requires_audited_physical_smoke":enabled and profile=="full",
            "physical_mode":"internal_single_clock_OOC_not_board"}


def periods(period):
    if normalize_clock_period_ns(period,decimals=2)!=period:raise ValueError("Invalid selected HLS period")
    return sorted({normalize_clock_period_ns(min(CLOCK_MAX_NS,max(CLOCK_MIN_NS,period*f)),decimals=2) for f in PERIOD_FACTORS})


def selected_trial(rows,*,budget,total):
    if len(rows)!=total or not 1<=budget<=total or [r["step"] for r in rows]!=list(range(total)):
        raise ValueError("Incomplete original hybrid trial sequence")
    return select_trial(rows[:budget])
