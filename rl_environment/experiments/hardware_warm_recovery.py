"""Local-only exclusive foreground execution and completed task boundaries."""
from contextlib import contextmanager
from pathlib import Path
import os


@contextmanager
def exclusive_job(root, ident):
    """The persistent lock file is NOT part of the original evidence tree."""
    from fcntl import flock, LOCK_EX, LOCK_NB, LOCK_UN
    root=Path(root).absolute()
    if root.is_symlink() or not ident or Path(ident).name!=ident or ident in (".",".."):
        raise ValueError("Unsafe native job lock destination")
    # Keep locks outside the job root; status/audit need not create anything.
    root.parent.mkdir(parents=True,exist_ok=True)
    lock_dir=root.parent.resolve()/f".{root.name}.warm-locks"
    if lock_dir.is_symlink():raise ValueError("Unsafe native lock directory")
    lock_dir.mkdir(exist_ok=True)
    fd=os.open(lock_dir/f"{ident}.lock",os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        try:flock(fd,LOCK_EX|LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError("Another native runner owns this warm job") from exc
        yield
    finally:
        flock(fd,LOCK_UN);os.close(fd)


def completed_task_prefix(dest, task_ids, calls):
    """Inspect only inventory; full source/native replay remains mandatory."""
    dest=Path(dest)
    if dest.is_symlink() or not dest.is_dir():raise ValueError("Unsafe or missing warm job root")
    if type(calls) is not int or calls<1 or len(task_ids)!=len(set(task_ids)):
        raise ValueError("Invalid registered warm job schedule")
    names={x.name for x in dest.iterdir()}
    if not (dest/"job.json").is_file() or (dest/"job.json").is_symlink():
        raise ValueError("Missing or unsafe original warm job receipt")
    found=names-{"job.json"}
    count=len(found)
    if count>len(task_ids) or found!=set(task_ids[:count]):
        raise ValueError("Warm job tasks are not a contiguous registered prefix")
    expected={"initialization.json",*(f"case_{i:04d}" for i in range(calls)),
              *(f"trial_{i:04d}.json" for i in range(calls))}
    for ident in task_ids[:count]:
        task=dest/ident
        if task.is_symlink() or not task.is_dir() or {p.name for p in task.iterdir()}!=expected:
            raise ValueError("Partial original warm task; no native retry")
        for name in expected:
            item=task/name
            if item.is_symlink() or (not item.is_dir() if name.startswith("case_") else not item.is_file()):
                raise ValueError("Unsafe or partial original warm task artifact")
    return count


def authorized_task_segment(total,start,calls,authorize,limit=None):
    if any(type(x) is not int for x in (total,start,calls,authorize)) or not 0<=start<=total or calls<1 or authorize<=0:
        raise ValueError("Explicit positive registered task segment budget required")
    if limit is not None and (type(limit) is not int or limit<1):
        raise ValueError("Positive completed-task segment limit required")
    stop=min(total,start+(limit if limit is not None else total))
    if stop==start or authorize!=(stop-start)*calls:
        raise ValueError("Authorized warm native calls differ from remaining task segment")
    return stop


def macro_inventory(dest,total):
    """Check exact completed-episode inventory and final checkpoint presence.

    These are filesystem observations only. Every original episode and final
    weight tensor still needs independent optimizer replay before reuse.
    """
    dest=Path(dest)
    if type(total) is not int or total<1 or dest.is_symlink() or not dest.is_dir():
        raise ValueError("Unsafe or missing macro training root")
    names={x.name for x in dest.iterdir()}
    episodes={x for x in names if x.startswith("episode_")}
    count=len(episodes)
    if count>total or episodes!={f"episode_{i:06d}" for i in range(count)}:
        raise ValueError("Macro episodes are not a contiguous prefix")
    permitted={"job.json",*episodes}
    if count==total and "checkpoint" in names:permitted.add("checkpoint")
    if names!=permitted:raise ValueError("Unexpected macro training inventory")
    if (dest/"job.json").is_symlink() or not (dest/"job.json").is_file():
        raise ValueError("Missing or unsafe original macro job receipt")
    for name in episodes:
        episode=dest/name
        expected={"initialization.json","case","trial.json"}
        if episode.is_symlink() or not episode.is_dir() or {p.name for p in episode.iterdir()}!=expected:
            raise ValueError("Partial original macro episode; cannot retry")
        for item in episode.iterdir():
            if item.is_symlink() or (not item.is_dir() if item.name=="case" else not item.is_file()):
                raise ValueError("Unsafe or partial original macro episode artifact")
    checkpoint=dest/"checkpoint"
    if "checkpoint" in names:
        expected={"manifest.json","shared_hardware_gnn.npz"}
        if checkpoint.is_symlink() or not checkpoint.is_dir() or {p.name for p in checkpoint.iterdir()}!=expected:
            raise ValueError("Partial or unsafe original final checkpoint; preserve evidence")
        if any(p.is_symlink() or not p.is_file() for p in checkpoint.iterdir()):
            raise ValueError("Unsafe original final checkpoint files")
    status=("COMPLETE_INVENTORY_REQUIRES_AUDIT" if "checkpoint" in names else
            "FINAL_CHECKPOINT_RECOVERY_REQUIRED" if count==total else "PREFIX_REQUIRES_AUDIT")
    return {"status":status,"completed_native_call_inventory":count,"remaining_native_calls":total-count}


def atomic_checkpoint(agent,dest,provenance):
    """Export a new final checkpoint without publishing a partial directory."""
    from tempfile import TemporaryDirectory
    dest=Path(dest)
    if dest.exists() or dest.is_symlink():raise FileExistsError("Original checkpoint already exists")
    # Keep temporary output outside the immutable episode/job inventory.
    # Caller holds the exclusive native job lock.
    with TemporaryDirectory(dir=dest.parent.parent,prefix=".macro-checkpoint-") as tmp:
        stage=Path(tmp)/"checkpoint"
        agent.save_private(stage,provenance)
        expected={"manifest.json","shared_hardware_gnn.npz"}
        if not stage.is_dir() or stage.is_symlink() or {p.name for p in stage.iterdir()}!=expected or any(p.is_symlink() or not p.is_file() for p in stage.iterdir()):
            raise ValueError("Incomplete staged final checkpoint")
        if dest.exists() or dest.is_symlink():raise FileExistsError("Original checkpoint appeared during export")
        stage.rename(dest)
