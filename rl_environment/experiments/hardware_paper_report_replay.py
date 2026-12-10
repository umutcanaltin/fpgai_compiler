"""Read-only report replay shared by verification and interrupted-report recovery."""
from pathlib import Path
from tempfile import TemporaryDirectory
from ..evaluation.hardware_execution_manifest import stage_argv
from ..evaluation.hardware_paper_verification import compare_reports,verify_summary


def replay_report(root,stage,*,invoke,read_json,artifacts,original=None):
    """Regenerate into a fresh sibling workspace and compare original data.

    Never substitute regenerated figure hashes for the original manifest.
    The original report inventory is checked before and after the replay.
    """
    args=stage.get("argv") or []
    flags=[f for f in ("--report","--output") if f in args]
    if stage["mode"]!="read_only" or len(flags)!=1:
        raise ValueError("Expected registered read-only report stage")
    flag=flags[0];output=Path(args[args.index(flag)+1])
    before=artifacts(root,stage)
    publication=stage["id"].endswith(".publication")
    summary=output/("publication_manifest.json" if publication else "summary.json")
    saved=read_json(summary)
    if original is not None and saved!=original:
        raise ValueError("Original report summary differs from stage result")
    with TemporaryDirectory(dir=root,prefix=".paper-verification-") as directory:
        tmp=Path(directory);dest=tmp/"regenerated"
        command=stage_argv(stage)
        command[command.index(flag)+1]=str(dest)
        result=invoke(tmp,command,None,stage["id"])
        regenerated=read_json(dest/summary.name)
        if regenerated!=result:
            raise ValueError("Regenerated report summary differs from runner result")
        verify_summary(saved,result,publication=publication)
        comparison=compare_reports(output,dest)
    if artifacts(root,stage)!=before:
        raise ValueError("Original report changed during regeneration")
    return saved,comparison
