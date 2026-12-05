"""Source-only target-contract tests, never hardware evidence."""
from types import SimpleNamespace
import pytest
from rl_environment.experiments.hardware_device_transfer import validate_target,retarget_records

def test_explicit_target_contract():
    target={"part":"new_part","resource_caps":[100,200,30,40,0],"max_parallel_units":8}
    assert validate_target(target,{"old_part"})==target
    for bad in ({**target,"part":"old_part"},{**target,"resource_caps":[1,2]},
                {**target,"resource_caps":[True,2,3,4,0]},{**target,"max_parallel_units":0}):
        with pytest.raises(ValueError):validate_target(bad,{"old_part"})

def test_retarget_preserves_original_cohort():
    def task(name,split):
        row={"id":name,"split":split,"part":"old_part","resource_caps":[1,2,3,4,0],
             "max_parallel_units":8,"onnx":"/private/model.onnx","samples":"/private/samples.npy",
             "max_absolute_error":.1,"initial_clock_ns":32.,"onnx_sha256":"a"*64}
        return SimpleNamespace(part="old_part",split=split,metadata=lambda:row)
    target={"part":"new_part","resource_caps":[100,200,30,40,0],"max_parallel_units":16}
    out=retarget_records([task("train","train"),task("test","test")],target,test_only=True)
    assert len(out)==1 and out[0]["id"]=="test"
    assert out[0]["onnx"]=="/private/model.onnx" and out[0]["samples"]=="/private/samples.npy"
    assert out[0]["initial_clock_ns"]==32. and out[0]["max_absolute_error"]==.1
    assert "onnx_sha256" not in out[0]
    assert all(out[0][key]==value for key,value in target.items())
