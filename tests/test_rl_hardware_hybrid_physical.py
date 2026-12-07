"""Prospective selection fixtures; no HLS or routed evidence."""
from types import SimpleNamespace
import pytest
from rl_environment.evaluation.hardware_hybrid_physical import hybrid_physical_contract,periods,selected_trial

def test_registered_cohort_and_budget():
    tasks=[SimpleNamespace(id=n,split=s) for n,s in (("a","test"),("b","test"),("z","test"),("v","validation"),("app","test"))]
    families={t.id:"dense" if t.id in ("a","z") else "conv" for t in tasks}
    strata={t.id:"unseen" for t in tasks}
    common=dict(seeds=[2,1],families=families,strata=strata,application_tasks={"app":"mlp"})
    warm=dict(enabled=True,split="test",calls_per_task=10,extended_cold_calls_per_task=30)
    full=hybrid_physical_contract(tasks,profile="full",warm=warm,**common)
    assert full["primary_task_ids"]==["b","a"] and full["seed"]==1
    assert full["task_ids"]==["b","a","app"] and full["secondary_application_task_ids"]==["app"]
    assert full["max_vivado_calls"]==63
    smoke=hybrid_physical_contract(tasks,profile="smoke",warm={**warm,"split":"validation"},**common)
    assert smoke["task_ids"]==["v"] and smoke["max_vivado_calls"]==21
    assert not smoke["full_requires_audited_physical_smoke"]
    assert hybrid_physical_contract(tasks,profile="full",warm={**warm,"enabled":False},**common)["max_vivado_calls"]==0

def test_equal_prefix_and_extended_selection():
    rows=[dict(step=i,qualified=v is not None,qualified_latency_ns=v) for i,v in enumerate([None,100.,90.,80.])]
    assert selected_trial(rows,budget=2,total=4)==rows[1]
    assert selected_trial(rows,budget=4,total=4)==rows[3]
    assert selected_trial(rows,budget=1,total=4) is None
    with pytest.raises(ValueError):selected_trial(rows[:-1],budget=2,total=4)
    assert periods(10.)==[9.,10.,11.]
    assert periods(2.)==[2.,2.2]
