import pytest
from rl_environment.evaluation.hardware_statistics import paired_budget_rows, summarize_budget

def trial(x, best):
    return {'qualified': x is not None, 'qualified_latency_ns': x, 'best_qualified_latency_ns': best}

def test_censored_curve():
    a={'a':[trial(None,None),trial(100.,100.)], 'b':[trial(None,None),trial(None,None)]}
    b={'a':[trial(80.,80.),trial(120.,80.)], 'b':[trial(None,None),trial(None,None)]}
    rows=paired_budget_rows(a,b,seed=1,split='test',baseline_label='random',candidate_label='ppo',calls=2)
    result=summarize_budget([r for r in rows if r['budget']==2],expected_seeds=[1],expected_tasks=['a','b'])
    assert result['candidate_win_score']==.75
    assert result['neither_feasible_cells']==1
    assert result['conditional_geometric_candidate_over_baseline_ratio']==pytest.approx(.8)
    assert result['intervals'] is None
    assert summarize_budget([rows[1]],expected_seeds=[1],expected_tasks=['a','b']) is None

def test_crossed_reproducibility():
    rows=[dict(seed=s,task_id=str(t),split='test',budget=10,baseline='random',candidate='ppo',baseline_best_ns=100.,candidate_best_ns=90.) for s in range(5) for t in range(10)]
    kwargs=dict(expected_seeds=range(5),expected_tasks=[str(t) for t in range(10)])
    x=summarize_budget(rows,**kwargs)
    assert x['candidate_win_score']==1.
    assert x['intervals']['win_score_95']==[1.,1.]
    assert x['intervals']['conditional_ratio_95']==pytest.approx([.9,.9])
    assert x==summarize_budget(rows[::-1],**kwargs)

def test_invalid_curve():
    with pytest.raises(ValueError,match='Best-so-far'):
        paired_budget_rows({'a':[trial(50.,60.)]},{'a':[trial(100.,100.)]},seed=1,split='test',baseline_label='random',candidate_label='ppo',calls=1)

def test_no_intervals_for_exploratory_other_budget():
    rows=[dict(seed=s,task_id=str(t),split='test',budget=1,baseline='random',candidate='ppo',baseline_best_ns=None,candidate_best_ns=None) for s in range(5) for t in range(10)]
    out=summarize_budget(rows,expected_seeds=range(5),expected_tasks=[str(t) for t in range(10)],request_intervals=False)
    assert out['candidate_win_score']==.5
    assert out['conditional_geometric_candidate_over_baseline_ratio'] is None
    assert out['intervals'] is None
    assert not out['intervals_suppressed_for_small_cohort']
