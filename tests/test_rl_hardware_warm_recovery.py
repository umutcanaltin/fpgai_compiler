"""Inventory and authorization CPU fixtures; no synthesis evidence."""
import pytest
from rl_environment.experiments.hardware_warm_recovery import completed_task_prefix,authorized_task_segment,exclusive_job,macro_inventory,atomic_checkpoint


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


def test_macro_complete_episodes_without_checkpoint_are_recoverable(tmp_path):
    root=tmp_path/"job";root.mkdir();(root/"job.json").write_text("{}")
    assert macro_inventory(root,1)["status"]=="PREFIX_REQUIRES_AUDIT"
    episode=root/"episode_000000";episode.mkdir()
    (episode/"initialization.json").write_text("{}")
    (episode/"case").mkdir();(episode/"trial.json").write_text("{}")
    row=macro_inventory(root,1)
    assert row["status"]=="FINAL_CHECKPOINT_RECOVERY_REQUIRED" and row["remaining_native_calls"]==0
    class Agent:
        def save_private(self,path,metadata):
            path.mkdir()
            (path/"manifest.json").write_text("{}")
            (path/"shared_hardware_gnn.npz").write_bytes(b"fixture")
    atomic_checkpoint(Agent(),root/"checkpoint",{})
    assert macro_inventory(root,1)["status"]=="COMPLETE_INVENTORY_REQUIRES_AUDIT"
    with pytest.raises(FileExistsError):atomic_checkpoint(Agent(),root/"checkpoint",{})
    (root/"checkpoint"/"shared_hardware_gnn.npz").unlink()
    with pytest.raises(ValueError,match="Partial"):macro_inventory(root,1)


def test_failed_checkpoint_export_never_publishes_partial_directory(tmp_path):
    root=tmp_path/"job";root.mkdir()
    class BadAgent:
        def save_private(self,path,metadata):
            path.mkdir();(path/"manifest.json").write_text("{}")
            raise RuntimeError("interrupted fixture")
    with pytest.raises(RuntimeError):atomic_checkpoint(BadAgent(),root/"checkpoint",{})
    assert not (root/"checkpoint").exists()
    assert list(root.iterdir())==[]
