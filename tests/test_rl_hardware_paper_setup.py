"""Setup regression uses actual catalog/plan and stubbed source preflight only."""
import json
import pytest
pytest.importorskip("onnx")
from rl_environment.experiments import hardware_paper_setup as setup
from rl_environment.experiments import hardware_experiment as experiment


def test_setup_prepares_matched_regimes_without_native(tmp_path, monkeypatch):
    monkeypatch.setattr(setup,"_source_revision",lambda:"a"*40)
    monkeypatch.setattr(experiment,"_source_revision",lambda:"a"*40)
    monkeypatch.setattr(setup,"_runtime_identity",lambda:{"fixture":True})
    monkeypatch.setattr(setup.shutil,"which",lambda _: "/fixture/g++")
    monkeypatch.setattr(setup,"source_preflight",lambda *a,**kw:{"native_vitis_calls":0,"fixture_only":True})
    monkeypatch.setattr(experiment,"run_campaign",lambda **kw:pytest.fail("native forbidden"))
    result=setup.setup(tmp_path/"study",seeds=[111,222,333])
    assert result["native_calls_by_setup"]==0 and not result["native_training_started"]
    assert len(result["registrations"])==2
    plans=[json.loads(open(s["full_plan"]).read()) for s in result["registrations"]]
    assert plans[0]["task_definitions"]==plans[1]["task_definitions"]
    assert plans[0]["options"]["clock_regime"]=="fixed"
    assert plans[1]["options"]["clock_regime"]=="search"
    assert all(s["smoke_calls"]==160 and s["full_calls"]==36600 for s in result["registrations"])
    assert not (tmp_path/"study"/"fixed"/"full_native").exists()
    assert (tmp_path/"study"/"setup.json").is_file()
    with pytest.raises(FileExistsError):
        setup.setup(tmp_path/"study",seeds=[111,222,333])


def test_setup_refuses_partial_application_intake(tmp_path):
    with pytest.raises(ValueError,match="both original"):
        setup.setup(tmp_path/"study",mlp_directory="only_mlp")
    assert not (tmp_path/"study").exists()
