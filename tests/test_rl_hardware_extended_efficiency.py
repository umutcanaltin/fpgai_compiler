"""Pure CPU fixtures, not FPGA evidence."""
import pytest
from rl_environment.evaluation.hardware_extended_efficiency import extended_efficiency_rows,summarize_extended_efficiency,amortization_rows


def trials(values):
    out=[];best=None
    for i,v in enumerate(values):
        if v is not None:best=v if best is None else min(best,v)
        out.append(dict(step=i,qualified=v is not None,qualified_latency_ns=v,best_qualified_latency_ns=best))
    return out


def compare(a,b,seed=1):
    return extended_efficiency_rows(a,b,seed=seed,split="test",baseline="cold_search",
        candidate="macro_trained_init_search",baseline_calls=4,candidate_calls=2)


def test_long_reference_not_short_prefix():
    rows=compare({"a":trials([200.,160.,120.,100.])},{"a":trials([105.,99.])})
    assert rows[0]["target_latency_ns"]==100.
    assert rows[0]["reference_calls_to_target"]==4
    assert rows[0]["candidate_calls_to_target"]==2
    assert rows[1]["candidate_calls_to_target"]==1
    stats=summarize_extended_efficiency(rows[:1],expected_seeds=[1],expected_tasks=["a"])
    assert stats["conditional_mean_native_calls_saved"]==2.
    result=amortization_rows(rows,[dict(seed=1,kind="macro",native_calls=101,vendor_seconds=200.)],expected_seeds=[1],expected_tasks=["a"])
    assert result[0]["break_even_networks_at_observed_mean"]==51


def test_censored_or_undefined_prevents_break_even():
    rows=compare({"a":trials([None,120.,110.,100.]),"b":trials([None]*4)},
                 {"a":trials([None,130.]),"b":trials([95.,90.])})
    exact=[r for r in rows if r["target_factor"]==1.]
    s=summarize_extended_efficiency(exact,expected_seeds=[1],expected_tasks=["a","b"])
    assert s["candidate_censored_cells"]==1 and s["undefined_reference_cells"]==1
    assert s["candidate_reach_fraction_all_registered"]==0.
    result=amortization_rows(rows,[dict(seed=1,kind="macro",native_calls=100)],expected_seeds=[1],expected_tasks=["a","b"])
    assert all(r["break_even_networks_at_observed_mean"] is None for r in result)
    with pytest.raises(ValueError):summarize_extended_efficiency(exact[:1],expected_seeds=[1],expected_tasks=["a","b"])


def test_negative_savings_and_invalid_curve():
    rows=compare({"a":trials([100.,110.,110.,110.])},{"a":trials([110.,100.])})
    result=amortization_rows(rows,[dict(seed=1,kind="macro",native_calls=100)],expected_seeds=[1],expected_tasks=["a"])
    assert result[0]["mean_calls_saved_if_all_reached"]==-1.
    assert result[0]["break_even_networks_at_observed_mean"] is None
    invalid=trials([100.,110.,110.,110.]);invalid[-1]["best_qualified_latency_ns"]=110.
    with pytest.raises(ValueError):compare({"a":invalid},{"a":trials([110.,100.])})
