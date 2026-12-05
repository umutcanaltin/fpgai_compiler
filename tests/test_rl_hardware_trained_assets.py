"""CPU fixture tests: never claim synthetic bytes are trained/native evidence."""
import json
import numpy as np
import pytest
from rl_environment.experiments import hardware_trained_assets as assets
from rl_environment.experiments.hardware_campaign import read_tasks, TASK_SCHEMA


def fixture(tmp_path, monkeypatch):
    folder = tmp_path / "asset"
    folder.mkdir()
    (folder / "model.onnx").write_bytes(b"CPU_FIXTURE_NOT_AN_ONNX_MODEL")
    original = np.zeros((3,1,28,28), dtype=np.float32)
    original[1].fill(.2)
    np.save(folder / "inputs.npy", original)
    np.save(folder / "labels.npy", np.array([0,1,2],dtype=np.int64))
    (folder / "metadata.json").write_text(json.dumps({"kind":"mlp"}))
    hashes = {name: assets._sha(folder/name) for name in ("model.onnx","inputs.npy","labels.npy")}
    monkeypatch.setattr(assets, "_validate", lambda *a, **k: {"files_sha256": hashes,"sample_count":3})
    prefix = tmp_path / "prefix.npy"
    np.save(prefix, original[:2].reshape(2,1,1,28,28))
    return folder, prefix


def test_trained_asset_prefix_and_heldout_only(tmp_path, monkeypatch):
    root, samples = fixture(tmp_path, monkeypatch)
    row = {"id":"test_trained_mnist_mlp","split":"test","onnx":str(root/"model.onnx"),
           "samples":str(samples),"part":"xc7z020clg400-1","resource_caps":[100,100,100,100,0],
           "max_absolute_error":.1,"trained_mnist_directory":str(root)}
    manifest = tmp_path/"tasks.json"
    manifest.write_text(json.dumps({"schema":TASK_SCHEMA,"tasks":[row]}))
    task = read_tasks(manifest)[0]
    assert task.trained_mnist_kind == "mlp"
    assert len(task.trained_mnist_asset_sha256) == 64
    manifest.write_text(json.dumps({"schema":TASK_SCHEMA,"tasks":[{**row,"split":"train"}]}))
    with pytest.raises(ValueError,match="test only"):
        read_tasks(manifest)
    np.save(samples, np.ones((2,1,1,28,28), dtype=np.float32))
    with pytest.raises(ValueError,match="exact sample prefix"):
        assets.verify_asset_task(root, root/"model.onnx", samples)


def test_trained_asset_tampering_detected(tmp_path, monkeypatch):
    root, samples = fixture(tmp_path, monkeypatch)
    assets.verify_asset_task(root, root/"model.onnx", samples)
    np.save(root/"labels.npy", np.array([9,9,9],dtype=np.int64))
    with pytest.raises(ValueError,match="changed while validating"):
        assets.verify_asset_task(root, root/"model.onnx", samples)
