"""Experiment planning and safety tests; no original vendor calls."""
from pathlib import Path
import pytest

pytest.importorskip("onnx")
from examples.make_hw_rl_scenario_demo import make_demo_catalog
from rl_environment.experiments import hardware_experiment as experiment
from rl_environment.experiments.hardware_campaign import read_tasks


def test_smoke_budget_schedule_and_frozen_controls(tmp_path, monkeypatch):
    manifest = make_demo_catalog(tmp_path / "catalog", clock_ns=32.)
    tasks = read_tasks(manifest.absolute())
    options = dict(tasks_path=manifest, root=tmp_path / "native",
                   source_sha="a"*40, profile="smoke", seeds=[111],
                   clock_regime="fixed", reward_mode="dense_latency",
                   reward_reference_ns=10000., ablations=False,
                   vitis="DO_NOT_CALL_VITIS", timeout=1)
    saved = experiment.build_plan(tasks, **options)
    assert saved["total_native_call_budget"] == 40
    assert saved["native_calls_by_split"] == {"train": 12, "validation": 28, "test": 0}
    assert len(saved["jobs"]) == 10
    assert not Path(saved["root"]).exists()
    jobs = {j["id"]: j for j in saved["jobs"]}
    control = jobs["s111_untrained_gnn_validation"]
    assert control["plan"]["evaluation"] is True
    assert control["plan"]["checkpoint_loaded_for_frozen_evaluation"] is None
    assert control["stochastic_evaluation"] is True
    assert jobs["s111_ppo_validation"]["requires"] == ["s111_ppo_train"]
    assert jobs["s111_ppo_validation"]["plan"]["schedule"] == control["plan"]["schedule"]
    monkeypatch.setattr(experiment, "_source_revision", lambda: "a"*40)
    monkeypatch.setattr(experiment, "run_campaign",
                        lambda **kw: pytest.fail("Native must not run"))
    with pytest.raises(ValueError, match="authorization"):
        experiment.execute_job(saved, "s111_ppo_train", 3)
    with pytest.raises(ValueError, match="100 distinct"):
        experiment.build_plan(tasks, **{**options, "profile": "full", "seeds": [111, 222, 333]})


def test_untrained_gnn_not_trainable(tmp_path):
    from rl_environment.experiments.hardware_campaign import campaign_plan
    tasks = read_tasks(make_demo_catalog(tmp_path / "catalog"))
    with pytest.raises(ValueError, match="Untrained GNN"):
        campaign_plan(tasks=tasks, split="train", method="untrained_gnn",
                      episodes=1, calls_per_episode=1, total_authorized_calls=None,
                      seed=111, evaluation=False, checkpoint=None, hidden=64,
                      ppo_epochs=3, ppo_clip=.2)


def test_optional_extended_controls_match_heldout_schedule(tmp_path):
    manifest = make_demo_catalog(tmp_path / "catalog", clock_ns=32.)
    tasks = read_tasks(manifest.absolute())
    plan = experiment.build_plan(
        tasks, tasks_path=manifest, root=tmp_path / "native",
        source_sha="a"*40, profile="smoke", seeds=[111],
        clock_regime="fixed", reward_mode="dense_latency",
        reward_reference_ns=10000., ablations=False,
        vitis="DO_NOT_CALL_VITIS", timeout=1, extended_controls=True)
    jobs = {j["id"]: j for j in plan["jobs"]}
    assert plan["total_native_call_budget"] == 52
    for name in ("gp_ucb", "parzen_local", "elite_mutation"):
        control = jobs[f"s111_{name}_validation"]
        assert control["plan"]["schedule"] == jobs["s111_random_validation"]["plan"]["schedule"]
        assert control["plan"]["baseline_adapts_within_episode"] is True
        assert control["plan"]["checkpoint_loaded_for_frozen_evaluation"] is None
        assert control["stochastic_evaluation"] is False
