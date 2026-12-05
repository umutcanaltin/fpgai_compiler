"""Source-only synthetic benchmark and report regressions."""
from collections import Counter
import json
import numpy as np
import pytest

pytest.importorskip("onnx")
from examples.make_hw_rl_benchmark_catalog import make_catalog
from rl_environment.experiments.hardware_campaign import read_tasks
from rl_environment.experiments.hardware_regimes import onnx_structure_sha256
from rl_environment.experiments.hardware_experiment import build_plan
from rl_environment.experiments import hardware_report


def test_catalog_is_structurally_disjoint_and_reproducible(tmp_path):
    opts = dict(seed=111, train_per_family=3, validation_per_family=2, test_per_family=2)
    a = read_tasks(make_catalog(tmp_path / "a", **opts))
    b = read_tasks(make_catalog(tmp_path / "b", **opts))
    assert Counter(t.split for t in a) == {"train": 6, "validation": 4, "test": 4}
    assert len({onnx_structure_sha256(t.onnx) for t in a}) == len(a)
    assert [(t.onnx_sha256, t.samples_sha256) for t in a] == [(t.onnx_sha256, t.samples_sha256) for t in b]
    for t in a:
        assert np.load(t.samples, allow_pickle=False).dtype == np.float32
    with pytest.raises(FileExistsError):
        make_catalog(tmp_path / "a", **opts)


def test_full_catalog_budget(tmp_path):
    manifest = make_catalog(tmp_path / "catalog")
    tasks = read_tasks(manifest)
    saved = build_plan(tasks, tasks_path=manifest, root=tmp_path / "native",
                       source_sha="a"*40, profile="full", seeds=[111,222,333],
                       clock_regime="fixed", reward_mode="dense_latency",
                       reward_reference_ns=10000., ablations=False,
                       vitis="DO_NOT_CALL_VITIS", timeout=1)
    assert saved["distinct_graphs_by_split"] == {"train":100, "validation":20, "test":20}
    assert saved["total_native_call_budget"] == 17400
    assert len(saved["jobs"]) == 51


def test_report_records_unrun_jobs_without_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware_report, "_rebuild", lambda saved: ())
    plan = {"source_revision_sha": "a"*40,
            "jobs": [{"id":"missing", "root":str(tmp_path / "never_started")}]}
    output = tmp_path / "report"
    result = hardware_report.report(plan, output)
    assert result["audited_jobs"] == 0
    assert result["job_status"] == [{"job":"missing", "status":"NOT_RUN"}]
    assert result["complete_experiment"] is False
    assert json.loads((output / "summary.json").read_text()) == result
    assert (output / "trials.csv").read_text() == ""


def test_diverse_catalog_has_registered_unseen_topologies_and_stress_samples(tmp_path):
    from rl_environment.experiments.hardware_regimes import onnx_topology_sha256
    manifest = make_catalog(tmp_path / "diverse", topology_diverse=True)
    tasks = read_tasks(manifest)
    plan = build_plan(tasks, tasks_path=manifest, root=tmp_path / "native",
                      source_sha="a"*40, profile="full", seeds=[111,222,333],
                      clock_regime="fixed", reward_mode="dense_latency",
                      reward_reference_ns=10000., ablations=False,
                      vitis="DO_NOT_CALL_VITIS", timeout=1)
    test_tasks = [t for t in tasks if t.split == "test"]
    strata = plan["heldout_topology_stratum_by_task"]
    assert Counter(strata[t.id] for t in test_tasks) == {
        "seen_ordered_topology": 10, "unseen_ordered_topology": 10}
    assert plan["distinct_ordered_topologies_by_split"]["train"] == 6
    assert len({onnx_structure_sha256(t.onnx) for t in tasks}) == 140
    assert plan["total_native_call_budget"] == 17400
    for task in tasks:
        data = np.load(task.samples, allow_pickle=False)
        assert len(data) == 8
        assert np.all(data[0] == 0) and np.all(data[1] == .75) and np.all(data[2] == -.75)
        assert plan["ordered_topology_sha256_by_task"][task.id] == onnx_topology_sha256(task.onnx)
    assert not (tmp_path / "native").exists()


def test_diverse_template_source_compilation(tmp_path):
    # Test all eight distinct ordered templates against the real compiler,
    # including the heldout skip and parallel branches. No native calls.
    from fpgai_research.frontend.onnx import load_onnx
    from rl_environment.environments.hardware_space import initial_state, validate_source
    from fpgai_research.architecture.resolver import TargetLimits
    manifest = make_catalog(tmp_path / "templates", topology_diverse=True,
                           train_per_family=3, validation_per_family=3, test_per_family=2)
    tasks = read_tasks(manifest)
    from rl_environment.experiments.hardware_regimes import onnx_topology_sha256
    seen = set()
    for task in tasks:
        digest = onnx_topology_sha256(task.onnx)
        if digest in seen:
            continue
        seen.add(digest)
        model = load_onnx(str(task.onnx))
        state = initial_state(model, part=task.part, clock_ns=task.initial_clock_ns,
                              resource_caps=task.resource_caps,
                              max_absolute_error=task.max_absolute_error,
                              limits=TargetLimits(max_parallel_units=task.max_parallel_units))
        assert validate_source(state)["source_compilable"] is True
    assert len(seen) == 8


def test_preregistered_learning_curve_keeps_final_test_checkpoint(tmp_path):
    manifest = make_catalog(tmp_path / "catalog")
    tasks = read_tasks(manifest)
    opts = dict(tasks_path=manifest, root=tmp_path / "native",
                source_sha="a"*40, profile="full", seeds=[111,222,333],
                clock_regime="fixed", reward_mode="dense_latency",
                reward_reference_ns=10000., ablations=False,
                vitis="DO_NOT_CALL_VITIS", timeout=1)
    plan = build_plan(tasks, **opts, learning_curve=True)
    assert plan["registered_learning_curve"]["checkpoint_episodes"] == [0,25,50,75,100]
    assert plan["registered_learning_curve"]["native_calls_for_intermediate_evaluation"] == 1800
    assert plan["total_native_call_budget"] == 19200
    jobs = {j["id"]: j for j in plan["jobs"]}
    for count in (25,50,75):
        job = jobs[f"s111_ppo_checkpoint_{count:04d}_validation"]
        assert job["plan"]["split"] == "validation"
        assert job["requires"] == ["s111_ppo_train"]
        assert job["plan"]["checkpoint_loaded_for_frozen_evaluation"].endswith(f"episode_{count-1:06d}")
        assert job["id"] in jobs["s111_ppo_test"]["requires"]
    assert jobs["s111_ppo_test"]["plan"]["checkpoint_loaded_for_frozen_evaluation"].endswith("episode_000099")
    assert not (tmp_path / "native").exists()


def test_learning_curve_report_missing_jobs_is_not_zero_performance(tmp_path):
    manifest = make_catalog(tmp_path / "catalog")
    tasks = read_tasks(manifest)
    plan = build_plan(tasks, tasks_path=manifest, root=tmp_path / "native",
                      source_sha="a"*40, profile="full", seeds=[111,222,333],
                      clock_regime="fixed", reward_mode="dense_latency",
                      reward_reference_ns=10000., ablations=False,
                      vitis="DO_NOT_CALL_VITIS", timeout=1, learning_curve=True)
    rows = hardware_report._learning_curve_rows(plan, {}, tasks)
    assert len(rows) == 5
    assert all(r["status"] == "INCOMPLETE_MATCHED_COHORT" for r in rows)
    assert all("candidate_win_score" not in r for r in rows)
    costs = hardware_report._cost_rows(plan, {})
    ppo = next(r for r in costs if r["seed"] == 111 and r["treatment"] == "ppo")
    assert ppo["planned_learning_curve_calls"] == 600
    assert ppo["planned_validation_calls"] == 800
    assert ppo["audited_learning_curve_calls"] == 0


def test_all_development_seeds_precede_any_test_job(tmp_path):
    manifest = make_catalog(tmp_path / "catalog")
    tasks = read_tasks(manifest)
    plan = build_plan(tasks, tasks_path=manifest, root=tmp_path / "native",
                      source_sha="a"*40, profile="full", seeds=[111,222,333],
                      clock_regime="fixed", reward_mode="dense_latency",
                      reward_reference_ns=10000., ablations=False,
                      vitis="DO_NOT_CALL_VITIS", timeout=1, learning_curve=True)
    development = {j["id"] for j in plan["jobs"] if j["plan"]["split"] != "test"}
    earlier = set()
    for job in plan["jobs"]:
        assert set(job["requires"]) <= earlier
        if job["plan"]["split"] == "test":
            assert set(job["requires"]) == development
        earlier.add(job["id"])


def test_primary_comparison_rejects_mismatched_initialization():
    runtime = {"policy_device": "cpu"}
    base = {"metadata": {"runtime_identity": runtime, "method": "untrained_gnn",
                         "initial_policy_sha256": "a"*64}}
    candidate = {"metadata": {"runtime_identity": runtime, "method": "ppo",
                              "message_passing": True, "trial_history": True,
                              "initial_policy_sha256": "a"*64}}
    hardware_report._verify_matched_initialization(base, candidate)
    candidate["metadata"]["initial_policy_sha256"] = "b"*64
    with pytest.raises(ValueError, match="identical seeded"):
        hardware_report._verify_matched_initialization(base, candidate)


def test_contract_ablation_has_matched_budget_and_distinct_label(tmp_path):
    manifest = make_catalog(tmp_path / "catalog")
    tasks = read_tasks(manifest)
    plan = build_plan(tasks, tasks_path=manifest, root=tmp_path / "native",
                      source_sha="a"*40, profile="full", seeds=[111,222,333],
                      clock_regime="fixed", reward_mode="dense_latency",
                      reward_reference_ns=10000., ablations=False,
                      vitis="DO_NOT_CALL_VITIS", timeout=1, contract_ablation=True)
    jobs = {j["id"]: j for j in plan["jobs"]}
    assert plan["total_native_call_budget"] == 21600
    for split in ("train", "validation", "test"):
        original = jobs[f"s111_ppo_{split}"]["plan"]
        masked = jobs[f"s111_ppo_no_contract_features_{split}"]["plan"]
        assert original["contract_features"] is True and masked["contract_features"] is False
        assert original["schedule"] == masked["schedule"]
        assert original["planned_max_original_vitis_calls"] == masked["planned_max_original_vitis_calls"]
