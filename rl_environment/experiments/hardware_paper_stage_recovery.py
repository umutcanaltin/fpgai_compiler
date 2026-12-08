"""Zero-native reconciliation of original case batches and individual jobs.

Uses the same immutable scientific audit contracts as their parent reports.
No native runner or vendor version probe is invoked.
"""
import argparse
import json
from pathlib import Path
import sys
from . import hardware_paper_campaign as paper
from ..evaluation.hardware_paper_campaign import validate_case_result


def audit_stage(root,ident):
    root,schedule=paper._plan(root)
    journal,complete,blocked=paper._journal(root,schedule)
    if ident not in blocked:raise ValueError("Expected an interrupted paper stage")
    stage=next(s for s in schedule["stages"] if s["id"]==ident)
    if not set(stage["requires"])<=set(complete):raise ValueError("Original prerequisite receipts missing")
    attempt=paper._json(journal/ident/"attempt.json")
    argv,_,skipped=paper._resolve(stage)
    if skipped is not None or attempt["argv"]!=argv or attempt["stage_sha256"]!=paper._digest(stage):
        raise ValueError("Original attempted case command differs from registration")
    parts=ident.split(".");base=Path(paper._arg(stage,"--root"))
    if stage["mode"]=="case":
        saved=paper._json(paper._arg(stage,"--plan-file"))
        if "hybrid_physical" in parts:
            from .hardware_hybrid_physical import audit
            result=audit(saved,paper._arg(stage,"--warm-root"),base,
                smoke_warm_root=paper._arg(stage,"--smoke-warm-root"),
                smoke_physical_root=paper._arg(stage,"--smoke-physical-root"))
        else:
            from .hardware_followup import audit
            result=audit(saved,base)
        reference=parts[-1]=="reference"
        flag="--run-reference-task" if reference else "--run-case" if "hybrid_physical" in parts else "--run-physical-case"
        ids=[argv[i+1] for i,v in enumerate(argv) if v==flag]
        key="task_id" if reference else "id"
        rows=[r for r in result["reference" if reference else "physical"] if r[key] in ids]
        output={"completed_reference_cases" if reference else "completed_cases":rows,
                "native_calls_by_reconciliation":0}
        validate_case_result(stage,output,ids)
        return output
    if "transfer" in parts and "--run-job" in argv:
        from .hardware_device_transfer import load
        from .hardware_followup import _audited_full
        from .hardware_experiment import audit_job,verify_smoke_acceptance,_case_tool_identity
        from .hardware_campaign import _read_jsonl
        saved,source,tasks,smoke=load(base)
        job=next(j for j in saved["jobs"] if j["id"]==paper._arg(stage,"--run-job"))
        _,original,_=_audited_full(source)
        acceptance=verify_smoke_acceptance(smoke)
        verdict=audit_job(job,tasks)
        identity=_case_tool_identity(_read_jsonl(Path(job["root"])/"trials.jsonl"))
        if verdict["status"]!="AUDITED_COMPLETE" or identity!=acceptance["tool_identity"] or identity!=original["tool_identity"]:
            raise ValueError("Original transfer evidence incomplete or tool identity differs")
        return {"job":job["id"],"audit":verdict,"native_calls_by_reconciliation":0}
    if "external" in parts and "--run-case" in argv:
        from .hardware_external import _load,_observations,_sha
        from .hardware_followup import _audited_full
        base,saved,source,_=_load(base)
        case_id=paper._arg(stage,"--run-case")
        row=next(r for r in saved["cases"] if r["case_id"]==case_id and r["prepared"])
        _,acceptance,_=_audited_full(source)
        case=base/case_id;receipt=paper._json(case/"native.json")
        identity=acceptance["tool_identity"]
        if (receipt.get("tool")!="vitis_hls" or receipt.get("executable")!=identity["executable"]
                or receipt.get("tool_version_output")!=identity["version_output"]
                or receipt.get("stdout_sha256")!=_sha(case/"stdout.log")
                or receipt.get("stderr_sha256")!=_sha(case/"stderr.log")
                or receipt.get("prepared_files_sha256")!=row["project_files_sha256"]):
            raise ValueError("Original external invocation provenance differs")
        output=_observations(case/"project",case,row,receipt)
        if output["status"]=="NATIVE_OUTPUT_NOT_AUDITED":
            raise ValueError("Original external outputs not independently auditable")
        return {**output,"native_calls_by_reconciliation":0}
    raise ValueError("Unsupported original stage audit")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",required=True);p.add_argument("--stage-id",required=True)
    a=p.parse_args(argv)
    try:
        print(json.dumps(audit_stage(a.root,a.stage_id),sort_keys=True,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,StopIteration) as e:
        print(f"Paper stage reconciliation stopped: {e}",file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
