"""Independently regenerate every registered paper report and physical audit.

Read-only native evidence, create-only temporary derived reports. No vendor
launch, optimizer update on heldout data, or replacement of original files.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
from . import hardware_paper_campaign as paper
from ..evaluation.hardware_execution_manifest import stage_argv
from ..evaluation.hardware_paper_verification import compare_reports,verify_summary


def verify_completed(root,schedule,journal,complete):
    if set(complete)!={s["id"] for s in schedule["stages"]}:
        raise ValueError("Complete original campaign before independent paper verification")
    checks=[];covered=set()
    # All report stages and physical audits independently reconstruct their
    # original source/native inputs and statistical outputs. Smoke and full
    # job replay are part of the underlying audit contracts.
    for stage in schedule["stages"]:
        ident=stage["id"];argv=stage.get("argv") or []
        output=paper._arg(stage,"--report") or paper._arg(stage,"--output")
        audit="--audit" in argv and ("followup" in ident.split(".") or "hybrid_physical" in ident.split("."))
        if not (output or audit):continue
        if stage["mode"]!="read_only":raise ValueError("Paper verification may only dispatch read-only stages")
        command=stage_argv(stage)
        receipt=complete[ident]
        original=paper._json(journal/ident/receipt.get("result_path","result.json"))
        with TemporaryDirectory(dir=root,prefix=".paper-verification-") as tmp:
            tmp=Path(tmp)
            if output:
                destination=tmp/"regenerated"
                flag="--report" if "--report" in command else "--output"
                command[command.index(flag)+1]=str(destination)
            print("Independent paper verification: "+ident,file=sys.stderr,flush=True)
            result=paper._invoke(tmp,command,None,ident)
            if paper.check_stage_result(stage,result)!=receipt["limitations"]:
                raise ValueError("Regenerated result coverage differs: "+ident)
            verify_summary(original,result,publication=ident.endswith(".publication"))
            comparison=compare_reports(output,destination) if output else {"compared_tables_and_json":[],"figure_inventory_and_nonempty_checked":[],"figure_bytes_not_compared":True}
            checks.append({"stage":ident,"status":"ORIGINAL_AUDIT_REGENERATED_AND_MATCHED",**comparison})
            covered.add(ident)
    needed={s for q in schedule["research_questions"] for s in q["result_stages"]}
    if not needed<=covered:raise ValueError("Paper verification lacks registered result-stage coverage: "+str(sorted(needed-covered)))
    # Revalidate journal after regeneration, so the final receipt binds the
    # original inputs/outputs and not a changed report tree.
    _,after,blocked=paper._journal(root,schedule)
    if blocked or after!=complete:raise ValueError("Original paper journal changed during verification")
    return {"schema":"fpgai-research/rl-paper-verification/v1","status":"REGISTERED_RESULT_STAGES_REGENERATED_AND_MATCHED",
            "setup_sha256":schedule["setup_sha256"],"source_revision_sha":schedule["source_revision_sha"],
            "completed_stage_receipts_sha256":paper._digest(complete),"verified_result_stages":sorted(covered),
            "checks":checks,"native_calls_by_verification":0,"original_report_files_unchanged":True,
            "independent_original_report_audits_reexecuted":True,
            "figure_inventory_verified_not_pixel_or_byte_equivalence":True,
            "source_unavailable_and_incomparable_results_not_converted_to_qualified":True,
            "statistical_superiority_claimed":False}
