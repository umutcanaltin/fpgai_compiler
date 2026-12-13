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
    assert plan["total_native_call_budget"] == 104
    assert jobs["s111_gp_ucb_validation"]["plan"]["original_vitis_calls_per_episode"] == 4
    for name in ("gp_ucb", "parzen_local", "elite_mutation"):
        control = jobs[f"s111_{name}_validation"]
        assert control["plan"]["schedule"] == jobs["s111_random_validation"]["plan"]["schedule"]
        assert control["plan"]["baseline_adapts_within_episode"] is True
        assert control["plan"]["checkpoint_loaded_for_frozen_evaluation"] is None
        assert control["stochastic_evaluation"] is False


def test_full_execution_gate_requires_pinned_smoke():
    saved = {"options": {"profile": "full", "smoke_plan_file": None}}
    with pytest.raises(ValueError, match="pinned --smoke-plan"):
        experiment._full_acceptance(saved, ())


def test_tool_identity_refuses_missing_or_mixed_versions(tmp_path):
    import json
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for case, version in ((a, "Vitis HLS 2023.2"), (b, "Vitis HLS 2024.2")):
        (case / "vitis_invocation.json").write_text(json.dumps({
            "tool_version_output": version, "executable": "/opt/vitis_hls"}))
    assert experiment._case_tool_identity([{"native_case": str(a)}])["version_output"] == "Vitis HLS 2023.2"
    with pytest.raises(ValueError, match="differing"):
        experiment._case_tool_identity([{"native_case": str(a)}, {"native_case": str(b)}])
    (a / "vitis_invocation.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance missing"):
        experiment._case_tool_identity([{"native_case": str(a)}])


def test_smoke_coverage_gate_no_positive_learning_requirement(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    tasks = (SimpleNamespace(id="a", split="train", onnx=Path("dense")),
             SimpleNamespace(id="b", split="validation", onnx=Path("conv")))
    monkeypatch.setattr(experiment, "_rebuild", lambda saved: tasks)
    monkeypatch.setattr(experiment, "onnx_operator_family", lambda path: path.name)
    monkeypatch.setattr(experiment, "audit_job", lambda *a: {
        "original_native_cases_replayed": 1, "qualified_cases": 1})
    jobs = []
    for task in tasks:
        root = tmp_path / task.id
        root.mkdir()
        case = root / "case"
        case.mkdir()
        (case / "vitis_invocation.json").write_text(json.dumps({
            "tool_version_output": "Vitis HLS 2023.2", "executable": "/opt/vitis_hls"}))
        (root / "trials.jsonl").write_text(json.dumps({
            "native_case": str(case), "task_id": task.id, "qualified": True}) + "\n")
        jobs.append({"id": task.id, "root": str(root), "plan": {"split": task.split}})
    saved = {"source_revision_sha": "a"*40, "options": {"profile": "smoke"},
             "jobs": jobs, "total_native_call_budget": 2}
    assert experiment.verify_smoke_acceptance(saved)["status"] == "AUDITED_SMOKE_ACCEPTED"
    root = tmp_path / "b"
    trial = json.loads((root / "trials.jsonl").read_text())
    trial["qualified"] = False
    (root / "trials.jsonl").write_text(json.dumps(trial) + "\n")
    with pytest.raises(ValueError, match="coverage"):
        experiment.verify_smoke_acceptance(saved)


def test_bulk_smoke_exact_remaining_budget_and_no_partial_retry(tmp_path, monkeypatch):
    manifest = make_demo_catalog(tmp_path / "catalog", clock_ns=32.)
    tasks = read_tasks(manifest.absolute())
    saved = experiment.build_plan(
        tasks, tasks_path=manifest, root=tmp_path / "native",
        source_sha="a"*40, profile="smoke", seeds=[111],
        clock_regime="fixed", reward_mode="dense_latency",
        reward_reference_ns=10000., ablations=False,
        vitis="DO_NOT_CALL_VITIS", timeout=1)
    monkeypatch.setattr(experiment, "_rebuild", lambda saved: tasks)
    monkeypatch.setattr(experiment, "execute_job",
                        lambda *a, **k: pytest.fail("Native must not run"))
    assert experiment.experiment_status(saved)["fresh_job_native_calls"] == 40
    with pytest.raises(ValueError, match="40 original Vitis calls"):
        experiment.run_smoke(saved, 39)
    job = saved["jobs"][0]
    Path(job["root"]).mkdir(parents=True)
    with pytest.raises(ValueError, match="Existing incomplete job"):
        experiment.run_smoke(saved, 40)


def test_policy_source_preflight_exercises_real_fresh_policies(tmp_path):
    pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    manifest = make_demo_catalog(tmp_path / "catalog", clock_ns=32.)
    tasks = read_tasks(manifest)
    plan = experiment.build_plan(
        tasks, tasks_path=manifest, root=tmp_path / "native", source_sha="a"*40,
        profile="smoke", seeds=[111], clock_regime="fixed",
        reward_mode="dense_latency", reward_reference_ns=10000., ablations=True,
        extended_controls=True, vitis="DO_NOT_CALL_VITIS", timeout=1,
    )
    from rl_environment.infrastructure import hardware_native
    # No vendor code may be reached from this preflight.
    from unittest.mock import patch
    with patch.object(hardware_native, "execute_native_case",
                      side_effect=AssertionError("source-only preflight invoked native")):
        result = experiment.source_preflight(
            tasks[:1], clock_regime="fixed", reward_mode="dense_latency",
            reward_reference_ns=10000., calls_per_episode=4,
            policy_plans=[j["plan"] for j in plan["jobs"]])
    assert result["native_vitis_calls"] == 0
    proposals = result["tasks"][0]["fresh_policy_proposals"]
    assert len(proposals) == 12
    assert {row["method"] for row in proposals} == {
        "actor_critic", "reinforce", "ppo", "random", "local_adaptive",
        "bayes_linear", "untrained_gnn", "gp_ucb", "parzen_local", "elite_mutation"}
    assert all(row["clock_ns"] == 32. for row in proposals)
    source_task = result["tasks"][0]
    assert source_task["initial_host_float_check"]["accepted"] is True
    assert source_task["source_only_novel_walk"]["steps"] == 4
    assert source_task["source_only_novel_walk"]["native_vitis_calls"] == 0
    assert source_task["source_packages"]
    assert all(p["native_vitis_calls"] == 0 for p in source_task["source_packages"])
    assert all(len(p["testbench_sha256"]) == 64 for p in source_task["source_packages"])
    assert not (tmp_path / "native").exists()


def test_optional_bottleneck_control_exact_smoke_budget(tmp_path):
    manifest = make_demo_catalog(tmp_path / "catalog", clock_ns=32.)
    plan = experiment.build_plan(read_tasks(manifest), tasks_path=manifest, root=tmp_path / "native",
        source_sha="a"*40, profile="smoke", seeds=[111], clock_regime="fixed",
        reward_mode="dense_latency", reward_reference_ns=10000., ablations=False,
        vitis="DO_NOT_CALL_VITIS", timeout=1, bottleneck_control=True)
    jobs = {j["id"]: j for j in plan["jobs"]}
    assert plan["total_native_call_budget"] == 44
    assert jobs["s111_bottleneck_coordinate_validation"]["plan"]["schedule"] == jobs["s111_random_validation"]["plan"]["schedule"]
    assert jobs["s111_bottleneck_coordinate_validation"]["plan"]["checkpoint_loaded_for_frozen_evaluation"] is None


def test_full_phase_exact_budget_and_no_implicit_retry(tmp_path, monkeypatch):
    def job(name, split, requires=()):
        return {"id":name,"root":str(tmp_path/name),"requires":list(requires),
                "plan":{"split":split,"planned_max_original_vitis_calls":2}}
    saved = {"options":{"profile":"full"},"root":str(tmp_path/"study"),"source_revision_sha":"a"*40,
             "jobs":[job("train_a","train"),job("train_b","train"),
                     job("val","validation",("train_a",)),
                     job("test","test",("train_a","train_b","val"))]}
    monkeypatch.setattr(experiment,"_rebuild",lambda _: ())
    monkeypatch.setattr(experiment,"_full_acceptance",lambda *a: {"tool_identity":{"exe":"fixture"}})
    launched=[]
    def execute(_saved, job, tasks, calls, *, acceptance, audited):
        assert acceptance["tool_identity"]=={"exe":"fixture"}
        assert set(job["requires"])<=audited
        launched.append((job["id"],calls))
        return {"independent_audit":{"status":"AUDITED_COMPLETE"}}
    monkeypatch.setattr(experiment,"_execute_admitted_job",execute)
    assert experiment.experiment_status(saved)["fresh_native_calls_by_phase"] == {"train":4,"validation":2,"test":2}
    with pytest.raises(ValueError,match="4 original Vitis calls"):
        experiment.run_phase(saved,"train",3)
    with pytest.raises(ValueError,match="Earlier or completed phase job missing"):
        experiment.run_phase(saved,"validation",2)
    assert not launched
    (tmp_path/"train_b").mkdir()
    with pytest.raises(ValueError,match="Existing incomplete job"):
        experiment.run_phase(saved,"train",2)
    assert not launched
    (tmp_path/"train_b").rmdir()
    result=experiment.run_phase(saved,"train",4)
    assert launched == [("train_a",2),("train_b",2)]
    assert result["other_phases_launched"] is False
    assert result["status"] == "AUDITED_PHASE_COMPLETE"


def test_full_phase_reuses_only_independently_audited_completed_jobs(tmp_path, monkeypatch):
    def job(name, split, deps=()):
        return {"id":name,"root":str(tmp_path/name),"requires":list(deps),
                "plan":{"split":split,"planned_max_original_vitis_calls":2}}
    a,b,c=job("train","train"),job("val_a","validation",("train",)),job("val_b","validation")
    saved={"options":{"profile":"full"},"root":str(tmp_path/"study"),"jobs":[a,b,c]}
    for j in (a,b):
        root=Path(j["root"]);root.mkdir()
        (root/"summary.json").write_text("{}")
    monkeypatch.setattr(experiment,"_rebuild",lambda _: ())
    acceptance_calls=[]
    def accept(*args):
        acceptance_calls.append(True)
        return {"tool_identity":{"exe":"fixture"}}
    monkeypatch.setattr(experiment,"_full_acceptance",accept)
    monkeypatch.setattr(experiment,"_read_jsonl",lambda *a: [])
    monkeypatch.setattr(experiment,"_case_tool_identity",lambda _: {"exe":"fixture"})
    audited,launched=[],[]
    def audit(job,tasks):
        audited.append(job["id"])
        return {"status":"AUDITED_COMPLETE"}
    monkeypatch.setattr(experiment,"audit_job",audit)
    def execute(_saved,job,tasks,calls,*,acceptance,audited):
        assert audited=={"train","val_a"}
        launched.append((job["id"],calls))
        return {"independent_audit":{"status":"AUDITED_COMPLETE"}}
    monkeypatch.setattr(experiment,"_execute_admitted_job",execute)
    out=experiment.run_phase(saved,"validation",2)
    assert audited==["train","val_a"]
    assert launched==[("val_b",2)]
    assert out["previously_completed_jobs"]==["val_a"]
    assert len(acceptance_calls)==1
    assert out["smoke_acceptance_reused_within_locked_phase_only"]


def test_readonly_campaign_audit_preserves_cpu_rng(monkeypatch):
    torch=pytest.importorskip("torch")
    from rl_environment.experiments import hardware_campaign as campaign
    before=torch.get_rng_state().clone()
    def fake(**kwargs):
        torch.rand(12)
        raise ValueError("fixture")
    monkeypatch.setattr(campaign,"_audit_campaign_impl",fake)
    with pytest.raises(ValueError,match="fixture"):
        campaign.audit_campaign(root="unused",tasks=())
    assert torch.equal(before,torch.get_rng_state())


def test_long_training_full_only_and_matched_budget(tmp_path):
    from examples.make_hw_rl_benchmark_catalog import make_catalog
    manifest=make_catalog(tmp_path/"catalog",seed=111,topology_diverse=True,clock_ns=32.)
    tasks=read_tasks(manifest)
    opts=dict(tasks_path=manifest,root=tmp_path/"native",source_sha="a"*40,
        profile="full",seeds=[111,222,333],clock_regime="search",
        reward_mode="dense_latency",reward_reference_ns=10000.,ablations=True,
        vitis="DO_NOT_CALL_VITIS",timeout=1,learning_curve=True,long_training=True)
    plan=experiment.build_plan(tasks,**opts)
    train=[j["plan"] for j in plan["jobs"] if j["plan"]["split"]=="train"]
    assert all(p["episodes"]==1000 and p["planned_max_original_vitis_calls"]==10000 for p in train)
    from collections import Counter
    assert set(Counter(train[0]["schedule"]).values())=={10}
    assert plan["registered_learning_curve"]["checkpoint_episodes"]==[0,250,500,750,1000]
    assert plan["registered_episode_training"]["minimum_1000_episode_protocol"]
    assert not Path(plan["root"]).exists()
    with pytest.raises(ValueError,match="requires full"):
        experiment.build_plan(tasks,**{**opts,"profile":"smoke"})
