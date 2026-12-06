"""CPU-only frequency objective regression. No fabricated native evidence."""
import pytest
from rl_environment.reward import hardware_trial_reward, hardware_objective_period_or_latency
from rl_environment.evaluation.hardware_followup_selection import select_trial

def reward(period, latency, qualified=True, mode="dense_frequency"):
    return hardware_trial_reward(mode=mode,previous_best_ns=None,updated_best_ns=latency,
        qualified=qualified,evaluated_latency_ns=latency,evaluated_clock_ns=period,reference_ns=10.)

def test_frequency_reward_prioritizes_qualified_shorter_period_not_cycles():
    assert reward(5.,50000.)>reward(10.,100.)
    assert reward(5.,100.)==reward(5.,50000.)
    assert reward(10.,100.,mode="dense_latency")>reward(5.,50000.,mode="dense_latency")
    assert reward(2.,None,False)==-.05
    assert reward(2.,100.)>reward(5.,100.)
    for bad in (None, float("nan"),1.99,32.01,5.001):
        with pytest.raises(ValueError):reward(bad,100.)

def test_frequency_selection_retains_failed_fastest_attempt_and_ties():
    rows=[{"qualified":False,"qualified_latency_ns":None,"requested_clock_ns":2.,"step":0},
          {"qualified":True,"qualified_latency_ns":100.,"requested_clock_ns":10.,"step":1},
          {"qualified":True,"qualified_latency_ns":500.,"requested_clock_ns":5.,"step":2},
          {"qualified":True,"qualified_latency_ns":400.,"requested_clock_ns":5.,"step":3}]
    assert select_trial(rows)["step"]==1
    assert select_trial(rows,frequency=True)["step"]==3
    assert select_trial(rows[:1],frequency=True) is None
