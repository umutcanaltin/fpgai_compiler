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
