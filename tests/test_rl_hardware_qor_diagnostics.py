import pytest
from rl_environment.evaluation.hardware_qor_diagnostics import pool_diagnostics,summarize_diagnostics

def fixture():
    a=[{"state_sha256":str(i),"source_edits":[]} for i in range(8)]
    b=[{**x,"prediction":{"predicted_feasible_probability":.8,"predicted_log_latency_over_reference":-i,
        "ranking_utility":i/8,"prediction_not_native_evidence":True}} for i,x in enumerate(a)]
    def trial(i,lat):return {"step":0,"task_id":"g","state_sha256":str(i),"qualified":lat is not None,"qualified_latency_ns":lat}
    return dict(candidates=a,pool_seed=1,selected_index=0),dict(candidates=b,pool_seed=1,selected_index=7),trial(0,20.),trial(7,10.)

def test_only_original_evaluated_candidates():
    rows=pool_diagnostics(*fixture(),seed=1,task_id="g",reference_ns=20.)
    assert len(rows)==2
    result=summarize_diagnostics(rows,seeds=[1],tasks=["g"])
    assert result["both_qualified_distinct_pairs"]==1 and result["conditional_pairwise_latency_concordance"]==1.
    assert result["arm_metrics"][0]["brier_score"]==pytest.approx(.04)
    assert result["arm_metrics"][0]["conditional_log_latency_mae"]==0
    with pytest.raises(ValueError):summarize_diagnostics(rows[:1],seeds=[1],tasks=["g"])

def test_unqualified_and_tampered_trials():
    a,b,x,y=fixture()
    y.update(qualified=False,qualified_latency_ns=None)
    rows=pool_diagnostics(a,b,x,y,seed=1,task_id="g",reference_ns=20.)
    assert rows[1]["absolute_log_latency_error"] is None
    assert summarize_diagnostics(rows,seeds=[1],tasks=["g"])["conditional_pairwise_latency_concordance"] is None
    y["state_sha256"]="6"
    with pytest.raises(ValueError):pool_diagnostics(a,b,x,y,seed=1,task_id="g",reference_ns=20.)
