"""CPU fixtures, never hardware evidence."""
import pytest
from rl_environment.evaluation.hardware_search_efficiency import efficiency_rows, summarize_efficiency


def curve(a,b,seed=1,task="g"):
    return [dict(seed=seed,task_id=task,split="test",baseline="random",candidate="ppo",
        budget=i,baseline_best_ns=x,candidate_best_ns=y) for i,(x,y) in enumerate(zip(a,b),1)]


def test_native_calls_to_equal_latency_and_tolerance():
    rows=efficiency_rows(curve([None,120.,100.,100.],[105.,100.,90.,90.]),calls=4)
    exact,near,loose=rows
    assert exact["reference_calls_to_target"]==3
    assert exact["candidate_calls_to_target"]==2
    assert exact["calls_saved_both_reached"]==1
    assert near["candidate_calls_to_target"]==1
    assert loose["candidate_target_reached_by_1"]
    assert exact["candidate_target_reached_by_5"] is None
    assert exact["candidate_first_qualified_call"]==1


def test_censoring_and_undefined_target():
    failed=efficiency_rows(curve([120.,100.],[None,110.]),calls=2)[0]
    missing=efficiency_rows(curve([None,None],[100.,90.],task="h"),calls=2)[0]
    assert failed["candidate_right_censored"] and failed["calls_saved_both_reached"] is None
    assert missing["target_latency_ns"] is None and not missing["candidate_right_censored"]
    result=summarize_efficiency([failed,missing],expected_seeds=[1],expected_tasks=["g","h"])
    assert result["reference_target_undefined_cells"]==1
    assert result["candidate_right_censored_cells"]==1
    assert result["mean_native_calls_saved_conditional_both_reached"] is None
    assert summarize_efficiency([failed],expected_seeds=[1],expected_tasks=["g","h"]) is None


def test_reject_incomplete_and_regressing_curve():
    with pytest.raises(ValueError):efficiency_rows(curve([None,100.],[None,90.]),calls=3)
    with pytest.raises(ValueError):efficiency_rows(curve([100.,110.],[90.,90.]),calls=2)
    with pytest.raises(ValueError):efficiency_rows(curve([100.,None],[90.,90.]),calls=2)
    row=efficiency_rows(curve([100.],[90.]),calls=1)[0]
    with pytest.raises(ValueError):summarize_efficiency([row,row],expected_seeds=[1],expected_tasks=["g"])


def test_complete_cohort_reports_conditional_savings_not_failures():
    first=efficiency_rows(curve([None,100.],[90.,90.]),calls=2)[0]
    second=efficiency_rows(curve([100.,100.],[110.,110.],task="h"),calls=2)[0]
    stats=summarize_efficiency([first,second],expected_seeds=[1],expected_tasks=["g","h"])
    assert stats["candidate_target_reach_fraction_given_defined_reference"]==.5
    assert stats["mean_native_calls_saved_conditional_both_reached"]==1.
    assert stats["candidate_reached_with_fewer_calls_cells"]==1
    assert stats["conditional_savings_not_unconditional_speedup"]
