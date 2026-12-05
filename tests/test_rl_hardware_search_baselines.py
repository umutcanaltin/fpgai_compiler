"""CPU-only search controls; no fake receipt constitutes native evidence."""
import numpy as np
import pytest
from types import SimpleNamespace

from rl_environment.agents import hardware_algorithms as methods


def observation():
    features = np.zeros((4, 24), dtype=np.float32)
    features[1, 5] = 1
    features[2, 6] = 1
    features[3, 7] = 1
    return {
        "action_mask": np.array([0, 1, 0, 1]),
        "action_features": features,
        "action_target_node": np.array([-1, 0, 0, 1]),
        "nodes": np.zeros((2, 40)),
        "global": np.zeros(20),
        "clock_bounds_ns": np.array([14., 14.]),
    }


@pytest.mark.parametrize("name", ["local_adaptive", "bayes_linear", "gp_ucb", "parzen_local", "elite_mutation"])
def test_baseline_deterministic_mask_clock_and_episode_reset(name, monkeypatch):
    a = methods.create_hardware_method(name, seed=123)
    b = methods.create_hardware_method(name, seed=123)
    # This stub exercises update mechanics only, not hardware correctness.
    monkeypatch.setattr(methods, "verify_original_hardware_step",
                        lambda *a, **k: True)
    for _ in range(5):
        x, y = a.choose(observation()), b.choose(observation())
        assert x == y
        assert x[0] in (1, 3) and x[1] == 14.
        info = {"original_vitis_audit": {"hls_estimated_latency_ns": 2000.}}
        env = SimpleNamespace(history=[{"clock_ns": 14.}])
        a.observe_native(x, -.005, info=info, env=env)
        b.observe_native(y, -.005, info=info, env=env)
    assert a.observations == 5
    assert a.updates == 0
    a.reset_episode()
    assert a.observations == 0 and a._mean is None and a._best is None


@pytest.mark.parametrize("name", ["local_adaptive", "bayes_linear", "gp_ucb", "parzen_local", "elite_mutation"])
def test_baseline_cannot_observe_metadata_without_original_gym(name):
    a = methods.create_hardware_method(name, seed=123)
    action = a.choose(observation())
    with pytest.raises((ValueError, KeyError)):
        a.observe_native(action, -.05, info={}, env=SimpleNamespace(
            history=[{"clock_ns": 14.}]))
    assert a.observations == 0


def test_baseline_utility_does_not_invent_qualified_latency():
    assert methods.AdaptiveHardwareSearch._utility(False, None) == 0.
    assert methods.AdaptiveHardwareSearch._utility(True, 100.) > methods.AdaptiveHardwareSearch._utility(True, 200.)
    with pytest.raises(ValueError):
        methods.AdaptiveHardwareSearch._utility(False, 100.)


@pytest.mark.parametrize("name", ["local_adaptive", "bayes_linear", "gp_ucb", "parzen_local", "elite_mutation"])
def test_adaptive_controls_exclude_refused_fixed_clock_proposal(name):
    policy = methods.create_hardware_method(name, seed=111)
    action = policy.choose(observation())
    policy.reject_proposal(action)
    next_action = policy.choose(observation())
    assert next_action != action
    assert next_action[0] in (1, 3) and next_action[1] == 14.
    assert policy.observations == 0
    policy.reject_proposal(next_action)
    with pytest.raises(RuntimeError, match="No untried"):
        policy.choose(observation())
    policy.reset_episode()
    assert not policy._rejected and not policy._archive


def test_bottleneck_coordinate_prefers_reducing_parallelism_under_pressure():
    from rl_environment.agents.hardware_bottleneck import bottleneck_scores
    obs = observation()
    obs["nodes"][1, 1] = 1.
    obs["nodes"][1, 28] = .2
    obs["action_features"][3, 23] = .1
    obs["action_features"][2, 5:13] = 0.
    obs["action_features"][2, 7] = 1.
    obs["action_features"][2, 23] = .3
    obs["action_target_node"][2] = 1
    audit = {"original_hls_resource_consumed": {"dsp": 9}, "resource_caps": {"dsp": 10},
             "hls_timing": {"hls_timing_feasible": True}, "gate_failures": []}
    pool = [(2, 14.), (3, 14.)]
    assert bottleneck_scores(obs, pool, audit)[1] > bottleneck_scores(obs, pool, audit)[0]
    audit["original_hls_resource_consumed"]["dsp"] = 1
    assert bottleneck_scores(obs, pool, audit)[0] > bottleneck_scores(obs, pool, audit)[1]
