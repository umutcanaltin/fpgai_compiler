"""Pure CPU fixtures, not measured external QoR."""
import pytest
from rl_environment.evaluation.hardware_external_grid import (grid_contract,case_id,budget_rows,QUALIFIED,INFEASIBLE)

def test_grid_matches_budget_and_default():
    grid=grid_contract(10,grid=True)
    assert len(grid)==len({(r["precision_bits"],r["integer_bits"],r["reuse_factor"]) for r in grid})==10
    assert grid[0]=={"slot":0,"precision_bits":16,"integer_bits":6,"reuse_factor":1}
    assert case_id("test",9,True)=="test__slot_09"
    assert grid_contract(10,grid=False)==grid[:1]
    with pytest.raises(ValueError):grid_contract(9,grid=True)

def _source():
    return [{"task_id":"a","step":0,"qualified":False,"qualified_latency_ns":None,"best_qualified_latency_ns":None},
            {"task_id":"a","step":1,"qualified":True,"qualified_latency_ns":5.,"best_qualified_latency_ns":5.}]

def test_audited_infeasibility_and_censoring():
    ext=[{"slot":0,"status":INFEASIBLE,"qualified":False,"qualified_latency_ns":None},
         {"slot":1,"status":QUALIFIED,"qualified":True,"qualified_latency_ns":10.}]
    rows=budget_rows(ext,_source(),seed=111,task_id="a",calls=2)
    assert [r["ppo_win_score"] for r in rows]==[.5,1.]
    assert rows[-1]["conditional_ppo_over_external_latency_ratio"]==.5
    ext[0]["status"]="DUPLICATE_GENERATED_DESIGN_NO_NATIVE_CALL"
    rows=budget_rows(ext,_source(),seed=111,task_id="a",calls=2)
    assert not any(r["matched_native_prefix"] for r in rows)
    assert all(r["ppo_win_score"] is None for r in rows)
    assert rows[-1]["external_best_observed_ns"]==10.

def test_reject_inconsistent_original_slots():
    ext=[{"slot":0,"status":QUALIFIED,"qualified":True,"qualified_latency_ns":10.},
         {"slot":1,"status":INFEASIBLE,"qualified":False,"qualified_latency_ns":None}]
    with pytest.raises(ValueError):budget_rows(ext[::-1],_source(),seed=111,task_id="a",calls=2)
    bad=_source();bad[1]["best_qualified_latency_ns"]=1.
    with pytest.raises(ValueError):budget_rows(ext,bad,seed=111,task_id="a",calls=2)
    ext[0]["qualified_latency_ns"]=None
    with pytest.raises(ValueError):budget_rows(ext,_source(),seed=111,task_id="a",calls=2)
