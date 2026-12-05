"""CPU fixture tests: never assert synthetic values are measured HLS."""
import pytest
from rl_environment.evaluation.hardware_clock_comparison import clock_budget_summary, clock_comparison_contract, METHODS


def fixture():
    values={"random":(100.,100.),"untrained_gnn":(100.,100.),"ppo":(200.,50.)}
    return [{"method":m,"seed":111,"task_id":"a","budget":1,
             "fixed_best_ns":values[m][0],"search_best_ns":values[m][1]} for m in METHODS]


def test_matched_clock_and_learning_advantage():
    summaries,interactions=clock_budget_summary(fixture(),seeds=[111],tasks=["a"],calls=1)
    assert len(summaries)==3
    assert next(x for x in summaries if x["method"]=="ppo")["candidate_win_score"]==1
    assert all(x["fixed_protocol_win_score"]==0 and x["search_protocol_win_score"]==1
               and x["search_minus_fixed_win_score"]==1 for x in interactions)
    assert not clock_comparison_contract(["fixed"])["enabled"]
    assert clock_comparison_contract(["fixed","search"])["enabled"]


def test_censoring_is_not_imputed():
    rows=fixture()
    for r in rows:r["fixed_best_ns"]=r["search_best_ns"]=None
    summaries,interactions=clock_budget_summary(rows,seeds=[111],tasks=["a"],calls=1)
    assert all(x["candidate_win_score"]==.5 and x["conditional_geometric_candidate_over_baseline_ratio"] is None for x in summaries)
    assert all(x["search_minus_fixed_win_score"]==0 for x in interactions)


def test_missing_or_duplicate_evidence_rejected():
    rows=fixture()
    with pytest.raises(ValueError,match="Incomplete"):clock_budget_summary(rows[:-1],seeds=[111],tasks=["a"],calls=1)
    with pytest.raises(ValueError,match="Duplicate"):clock_budget_summary(rows+[rows[0]],seeds=[111],tasks=["a"],calls=1)
    with pytest.raises(ValueError,match="Invalid qualified"):clock_budget_summary([{**rows[0],"fixed_best_ns":float("inf")},*rows[1:]],seeds=[111],tasks=["a"],calls=1)
