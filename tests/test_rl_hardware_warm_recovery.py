"""Inventory and authorization CPU fixtures; no synthesis evidence."""
import pytest
from rl_environment.experiments.hardware_warm_recovery import completed_task_prefix,authorized_task_segment,exclusive_job


def create_task(root,ident,calls):
    task=root/ident;task.mkdir()
    (task/"initialization.json").write_text("{}")
    for i in range(calls):
        (task/f"case_{i:04d}").mkdir()
        (task/f"trial_{i:04d}.json").write_text("{}")


def test_completed_prefix_refuses_partial_and_noncontiguous(tmp_path):
    root=tmp_path/"job";root.mkdir();(root/"job.json").write_text("{}")
    assert completed_task_prefix(root,["a","b"],2)==0
    create_task(root,"a",2)
    assert completed_task_prefix(root,["a","b"],2)==1
    create_task(root,"b",2)
    assert completed_task_prefix(root,["a","b"],2)==2
    (root/"b"/"trial_0001.json").unlink()
    with pytest.raises(ValueError,match="Partial"):completed_task_prefix(root,["a","b"],2)
    with pytest.raises(ValueError,match="contiguous"):completed_task_prefix(root,["b","c"],2)


def test_exact_segment_authorization():
    assert authorized_task_segment(5,0,10,20,2)==2
    assert authorized_task_segment(5,2,10,30)==5
    with pytest.raises(ValueError):authorized_task_segment(5,2,10,50)
    with pytest.raises(ValueError):authorized_task_segment(5,5,10,0)
    with pytest.raises(ValueError):authorized_task_segment(5,0,10,True)


def test_exclusive_foreground_lock(tmp_path):
    root=tmp_path/"evidence"
    with exclusive_job(root,"s1_cold_search"):
        assert not root.exists()
        with pytest.raises(RuntimeError,match="Another native runner"):
            with exclusive_job(root,"s1_cold_search"):pass
    with exclusive_job(root,"s1_cold_search"):pass
