"""Original-record-shaped synthetic diagnostics fixtures, no vendor evidence."""
from copy import deepcopy
import pytest
from rl_environment.evaluation.hardware_macro_diagnostics import episode_diagnostic,summarize_macro_training
from rl_environment.evaluation.hardware_initializer_termination import termination_summary


def fixture():
    job={"id":"job","seed":1,"schedule":["a","b","b","a"],"native_calls":4}
    pairs=[]
    for i,task in enumerate(job["schedule"]):
        trace=[{"action_index":0,"accepted":True,"source_termination":True}]
        state=f"state{i}";q=i!=1
        initial={"episode":i,"task_id":task,"candidate_state_sha256":state,"sampled_source_trace":trace,
                 "max_source_edits":4,"initializer_termination":termination_summary(trace,4,require_complete=True),"requested_clock_ns":10.}
        epoch={"epoch":1,"loss":.5,"actor_loss":.1,"critic_loss":.1,"entropy_loss":-.01,
               "supervised_feasibility_loss":1.,"gradient_norm_before_clip":2.,"ppo_clipped_fraction":.5}
        trial={"episode":i,"task_id":task,"original_native_calls":1,"reward":.3 if q else -.05,
               "native_audit":{"native_calls_by_audit":0,"state_sha256":state,"evidence":"E3-HLS-synthesis-report","qualified":q,
                               "hls_estimated_latency_ns":100. if i==0 else 50. if q else None,"requested_clock_ns":10.},
               "gradient":{"algorithm":"ppo","audited_steps":1,"qualified_steps":int(q),"source_state_sha256":[state],
                           "original_native_calls_by_optimizer":0,"gradient_epochs":[epoch],"total_optimizer_updates":i+1}}
        pairs.append((initial,trial))
    return job,pairs


def test_training_passes_keep_feasibility_and_conditional_ratio_separate():
    job,pairs=fixture()
    rows=[episode_diagnostic(job,*pair) for pair in pairs]
    a,b=summarize_macro_training([job],rows)
    assert a["qualified_fraction"]==.5 and b["qualified_fraction"]==1.
    assert b["both_first_and_current_qualified_graphs"]==1
    assert b["geomean_latency_ratio_to_first_pass_if_both_qualified"]==pytest.approx(.5)
    assert b["policy_stop_fraction"]==1. and b["cumulative_unique_task_design_pairs"]==4
    with pytest.raises(ValueError):summarize_macro_training([job],rows[:-1])


def test_nonfinite_or_mismatched_training_record_refused():
    job,pairs=fixture()
    initial,trial=deepcopy(pairs[0])
    trial["gradient"]["gradient_epochs"][0]["loss"]=float("nan")
    with pytest.raises(ValueError):episode_diagnostic(job,initial,trial)
    initial,trial=deepcopy(pairs[1]);trial["native_audit"]["hls_estimated_latency_ns"]=1.
    with pytest.raises(ValueError):episode_diagnostic(job,initial,trial)
