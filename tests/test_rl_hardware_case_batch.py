"""Pure explicit-case admission tests, no vendor tools."""
import pytest
from rl_environment.evaluation.hardware_case_batch import authorized_case_ids,assert_fresh_physical

def test_exact_batch_ids_and_budget():
    assert authorized_case_ids(["a","b"],2,maximum=3,registered=["a","b","c"])==["a","b"]
    for ids,n in ((["a","a"],2),(["a","b"],1),(["a"],True),([],0),(["../a"],1),("a",1)):
        with pytest.raises(ValueError):authorized_case_ids(ids,n)
    with pytest.raises(ValueError):authorized_case_ids(["a","b"],2,maximum=1)
    with pytest.raises(ValueError):authorized_case_ids(["a","b"],2,registered=["a"])

def test_attempt_markers_refused(tmp_path):
    vd=tmp_path/"physical"/"a"/"vivado";vd.mkdir(parents=True)
    assert assert_fresh_physical(tmp_path,"a")==vd
    for name in ("vivado_invocation.json","logs","reports",".launch.lock"):
        marker=vd/name;marker.touch()
        with pytest.raises(FileExistsError):assert_fresh_physical(tmp_path,"a")
        marker.unlink()
    with pytest.raises(ValueError):assert_fresh_physical(tmp_path,"b")

def test_manifest_case_batch_expands_repeated_flag():
    from rl_environment.evaluation.hardware_execution_manifest import stage_argv,CALLS,CASE
    stage={"mode":"case","max_hls_calls":0,"max_vivado_calls":3,"argv":["-m","example","--run-case",CASE,"--authorize-calls",CALLS]}
    assert stage_argv(stage,authorize=2,case=["a","b"])==["-m","example","--run-case","a","--run-case","b","--authorize-calls","2"]
    assert stage_argv(stage,authorize=1,case="a")[-4:]==["--run-case","a","--authorize-calls","1"]
    with pytest.raises(ValueError):stage_argv(stage,authorize=2,case=["a","a"])
