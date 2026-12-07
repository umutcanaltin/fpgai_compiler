"""Prospective phase admission tests; no native programs."""
import pytest
from rl_environment.evaluation.hardware_warm_phase import phase_schedule

def test_exact_fresh_budget_and_complete_reuse():
    rows=[dict(id="a",status="COMPLETE_INVENTORY_REQUIRES_AUDIT",native_calls=10,remaining_native_calls=0,completed_native_call_inventory=10),
          dict(id="b",status="FRESH",native_calls=20,remaining_native_calls=20)]
    complete,fresh,total=phase_schedule(rows,authorize=20)
    assert [r["id"] for r in complete]==["a"] and [r["id"] for r in fresh]==["b"] and total==20
    assert phase_schedule(rows[:1],authorize=0)[2]==0
    for value in (0,30,True,None):
        with pytest.raises(ValueError):phase_schedule(rows,authorize=value)

def test_partial_or_unsafe_blocks_whole_phase():
    for status in ("PREFIX_REQUIRES_AUDIT","BLOCKED_PARTIAL_OR_UNSAFE"):
        with pytest.raises(ValueError,match="resume explicitly"):
            phase_schedule([dict(id="a",status=status,native_calls=10,remaining_native_calls=5)],authorize=5)
