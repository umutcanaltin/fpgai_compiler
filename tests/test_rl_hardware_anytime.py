import pytest
from rl_environment.evaluation.hardware_anytime import anytime_rows,summarize_anytime

def curve(a,b,task="g"):
    return [dict(seed=1,split="test",task_id=task,baseline="cold",candidate="rl",
                 budget=i,baseline_best_ns=x,candidate_best_ns=y)
            for i,(x,y) in enumerate(zip(a,b),1)]

def test_early_feasibility_and_late_tie():
    rows=anytime_rows(curve([None,None,5],[10,5,5]),calls=3)
    r=rows[0]
    assert r["candidate_anytime_win_score"]==pytest.approx(2.5/3)
    assert r["baseline_first_feasible_call"]==3
    assert r["candidate_first_feasible_call"]==1
    s=summarize_anytime(rows,expected_seeds=[1],expected_tasks=["g"])
    assert s["feasible_prefix_fraction_difference"]==pytest.approx(2/3)

def test_censoring_and_incomplete_cohort():
    rows=anytime_rows(curve([None,None],[None,None]),calls=2)
    s=summarize_anytime(rows,expected_seeds=[1],expected_tasks=["g"])
    assert s["candidate_anytime_win_score"]==.5
    assert s["candidate_censored_cells"]==1
    assert rows[0]["candidate_first_feasible_call"] is None
    assert summarize_anytime(rows,expected_seeds=[1,2],expected_tasks=["g"]) is None
    with pytest.raises(ValueError):summarize_anytime(rows*2,expected_seeds=[1],expected_tasks=["g"])

@pytest.mark.parametrize("a,b,calls",[
    ([5,None],[None,None],2),([5,6],[1,1],2),([True],[1],1),
    ([float("nan")],[1],1),([5],[2],2)])
def test_bad_curve(a,b,calls):
    with pytest.raises(ValueError):anytime_rows(curve(a,b),calls=calls)
