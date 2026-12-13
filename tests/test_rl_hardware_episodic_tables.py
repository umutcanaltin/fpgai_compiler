"""CPU-only table arithmetic fixtures; never native hardware evidence."""
import pytest
from rl_environment.evaluation.hardware_episodic_tables import episode_tables,window_tables


def fixture(mode="dense_latency"):
    job={"id":"s111_ppo_train","plan":{"method":"ppo","seed":111,"split":"train",
         "clock_regime":"search","reward_mode":mode,"reward_reference_ns":10.,
         "message_passing":True,"trial_history":True,"contract_features":True,
         "episodes":2,"original_vitis_calls_per_episode":3,"schedule":["a","a"]}}
    episodes=[];trials=[]
    for i in range(2):
        vals=[None,100.,120.] if i==0 else [None,None,None]
        clocks=[5.,10.,4.]
        rewards=[-.05,.3,.2] if i==0 else [-.05]*3
        episodes.append({"episode":i,"task_id":"a","initial_state_sha256":"same",
            "native_calls":3,"qualified_calls":2 if i==0 else 0,
            "reward_sum":sum(rewards),"best_qualified_latency_ns":100. if i==0 else None,
            "gradient_receipt":{"total_optimizer_updates":3*(i+1),"discounted_first_return":.3}})
        for j in range(3):
            trials.append({"episode":i,"step":j,"task_id":"a","reward":rewards[j],
                "qualified":vals[j] is not None,"qualified_latency_ns":vals[j],
                "requested_clock_ns":clocks[j],"native_state_sha256":str(j)})
    return job,episodes,trials


def test_latency_episode_curves_preserve_null_and_first_best():
    job,e,t=fixture()
    rows,steps=episode_tables(job,e,t)
    assert rows[0]["first_best_observed_call"]==2
    assert rows[0]["first_qualified_call"]==2
    assert steps[2]["best_observed_objective_ns"]==100.
    assert rows[1]["first_best_observed_call"] is None
    assert rows[1]["no_feasible_design_censored"]
    assert rows[1]["cumulative_native_calls"]==6
    blocks=window_tables(rows,size=2)
    assert blocks[0]["no_feasible_episode_count"]==1
    assert blocks[0]["unique_networks"]==1
    assert blocks[0]["median_first_best_observed_call_conditional"]==2


def test_frequency_uses_shortest_qualified_period_not_latency():
    job,e,t=fixture("dense_frequency")
    rows,steps=episode_tables(job,e,t)
    assert rows[0]["best_observed_objective_ns"]==4.
    assert rows[0]["first_best_observed_call"]==3
    assert rows[0]["best_observed_requested_mhz"]==250.
    assert steps[0]["best_observed_objective_ns"] is None


def test_incomplete_or_changed_episode_refused():
    job,e,t=fixture()
    with pytest.raises(ValueError,match="Incomplete"):
        episode_tables(job,e,t[:-1])
    e[0]["reward_sum"]=99
    with pytest.raises(ValueError,match="return differs"):
        episode_tables(job,e,t)


def test_completed_prefix_is_explicit_and_never_admits_partial_episode():
    job,e,t=fixture()
    with pytest.raises(ValueError,match="Incomplete"):
        episode_tables(job,e[:1],t[:3])
    rows,steps=episode_tables(job,e[:1],t[:3],allow_completed_prefix=True)
    assert rows[0]["complete_registered_job"] is False
    assert rows[0]["registered_episodes"]==2
    assert rows[0]["completed_episodes_in_export"]==1
    assert rows[0]["best_observed_state_sha256"]=="1"
    with pytest.raises(ValueError,match="Incomplete"):
        episode_tables(job,e[:1],t[:4],allow_completed_prefix=True)
