import pytest
from rl_environment.evaluation.hardware_latency_decomposition import decompose_pair,summarize_decomposition

def row(i,c,p,*,qualified=True,warm=False):
    audit={"requested_clock_ns":p,"hls_worst_case_cycles" if warm else "raw_hls_worst_case_cycles":c}
    return {"task_id":"g","step":i,"qualified":qualified,"qualified_latency_ns":c*p if qualified else None,
            "requested_clock_ns":p,"native_audit" if warm else "original_audit":audit}

def pair(a,b,n=2):
    return decompose_pair(a,b,seed=1,task_id="g",baseline="a",candidate="b",budget=n,cohort="base")

def test_best_latency_not_fastest_clock_and_multiplicative_factors():
    a=[row(0,20,10),row(1,100,2)]
    b=[row(0,10,5,warm=True),row(1,100,2,warm=True)]
    r=pair(a,b)
    assert r["baseline_cycles"]==20 and r["candidate_cycles"]==10
    s=summarize_decomposition([r],seeds=[1],cohorts={"base":["g"]})[0]
    assert s["geometric_cycle_ratio"]==pytest.approx(.5)
    assert s["geometric_requested_period_ratio"]==pytest.approx(.5)
    assert s["geometric_latency_ratio"]==pytest.approx(.25)

def test_censored_pairs_and_tampered_latency():
    r=pair([row(0,20,10,qualified=False)],[row(0,10,5)],1)
    s=summarize_decomposition([r],seeds=[1],cohorts={"base":["g"]})[0]
    assert s["candidate_only_qualified"]==1 and s["geometric_cycle_ratio"] is None
    with pytest.raises(ValueError):summarize_decomposition([r,r],seeds=[1],cohorts={"base":["g"]})
    bad=row(0,10,5);bad["qualified_latency_ns"]=1
    with pytest.raises(ValueError):pair([row(0,20,10)],[bad],1)
