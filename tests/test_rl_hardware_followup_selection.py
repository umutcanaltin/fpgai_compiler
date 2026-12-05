"""Pure prospective selection; fixture latencies are not vendor evidence."""
from types import SimpleNamespace
import pytest
from rl_environment.evaluation.hardware_followup_selection import followup_contract,select_trial


def test_preselected_task_cells_and_no_application_leakage():
    tasks=[SimpleNamespace(id=n,split="test") for n in ("z","a","b","application")]
    families={"a":"dense","z":"dense","b":"conv","application":"conv"}
    strata={n:"seen" for n in families}
    plan=followup_contract(tasks,seeds=[222,111],families=families,strata=strata,
                           application_tasks={"application":"mlp"},profile="full")
    assert plan["physical_task_ids"]==["b","a"]
    assert plan["physical_seed"]==111
    assert plan["physical_max_vivado_calls"]==6
    assert "application" in plan["reference_task_ids"]


def test_selection_ties_and_no_replacement():
    rows=[{"qualified":True,"qualified_latency_ns":10,"step":1},
          {"qualified":False,"qualified_latency_ns":None,"step":0},
          {"qualified":True,"qualified_latency_ns":10,"step":2}]
    assert select_trial(rows)==rows[0]
    assert select_trial([rows[1]]) is None
    with pytest.raises(ValueError):select_trial([])
    with pytest.raises(ValueError):select_trial([{"qualified":False,"qualified_latency_ns":1,"step":0}])
