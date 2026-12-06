"""Isolated CPU fixtures for audited clock statistics; no native evidence."""
import pytest
from rl_environment.evaluation.hardware_frequency import frequency_contract, period_trials, paired_frequency_rows, summarize_frequency

def trial(step,clock,latency):
    return {"step":step,"requested_clock_ns":clock,"qualified":latency is not None,"qualified_latency_ns":latency}

def test_best_frequency_censoring_and_tie_break():
    rows=period_trials([trial(0,2.,None),trial(1,10.,100.),trial(2,5.,500.),trial(3,5.,400.)])
    assert [r["best_qualified_requested_frequency_mhz"] for r in rows]==[None,100.,200.,200.]
    assert rows[-1]["selected_clock_design_latency_ns"]==400.
    assert rows[-1]["selected_step"]==3
    assert not any(r["search_ceiling_reached"] for r in rows)
    assert period_trials([trial(0,2.,100.)])[0]["search_ceiling_reached"]
    assert frequency_contract()["global_maximum_proven"] is False

def test_paired_frequency_win_and_inverse_period_ratio():
    a={"a":[trial(0,10.,10.)]}
    b={"a":[trial(0,5.,10000.)]}
    rows=paired_frequency_rows(a,b,seed=1,split="test",baseline="random",candidate="ppo",calls=1)
    result=summarize_frequency(rows,seeds=[1],tasks=["a"])
    assert result["candidate_win_score"]==1
    assert result["conditional_geometric_candidate_over_baseline_frequency_ratio"]==pytest.approx(2.)
    assert rows[0]["candidate_best_frequency_mhz"]==200.
    assert summarize_frequency(rows,seeds=[1,2],tasks=["a"]) is None
    with pytest.raises(ValueError):period_trials([trial(1,2.,None)])
    with pytest.raises(ValueError):period_trials([trial(0,5.001,100.)])
