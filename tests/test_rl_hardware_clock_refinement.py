"""CPU-only clock acquisition fixtures."""
import pytest
from rl_environment.evaluation.hardware_clock_refinement import clock_candidates,is_clock_slot


def test_clock_slots_preserve_equal_prefix():
    assert [i for i in range(10) if is_clock_slot(i)]==[1,4,7]
    assert [i for i in range(30) if is_clock_slot(i)][:3]==[1,4,7]
    with pytest.raises(ValueError):is_clock_slot(-1)


def test_refinement_direction_and_finer_neighborhood():
    faster=clock_candidates(10.,[10.],prefer_slower=False)
    slower=clock_candidates(10.,[10.],prefer_slower=True)
    assert faster[0]==8.5 and slower[0]==11.5
    later=clock_candidates(10.,[10.,8.5,11.5],prefer_slower=False)
    assert later[0]==9.25
    assert 10. not in later and 8.5 not in later and 11.5 not in later
    assert len(later)==len(set(later))


def test_bounds_and_invalid_native_history():
    assert all(2.<x<=32. for x in clock_candidates(2.,[2.],prefer_slower=False))
    assert all(2.<=x<32. for x in clock_candidates(32.,[32.],prefer_slower=True))
    for observations in ([8.], [10.,10.], [10.,8.123], [10.,float("nan")]):
        with pytest.raises(ValueError):clock_candidates(10.,observations,prefer_slower=False)
