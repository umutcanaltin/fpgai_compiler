"""Run the preregistered paper in two explicit foreground blocks.

A journal is orchestration provenance, NOT independent scientific evidence.
Original runners retain their source/native audits and immutable evidence.
Never retry an interrupted stage or overwrite its original outputs.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .hardware_warm_recovery import exclusive_job
from ..evaluation.hardware_paper_io import final_json as _last_json,read_final_json,publish_json_new,strict_decoder
from ..evaluation.hardware_paper_destination import fresh_bundle
from ..evaluation.hardware_execution_manifest import stage_argv
from ..evaluation.hardware_paper_campaign import (SCHEMA,campaign_schedule,admit_block,admit_all,admit_next,next_stage,remaining_block_maxima,check_stage_result,paper_questions,validate_case_result)


def _regular_file(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>128*1024*1024:
        raise ValueError("Missing or unsafe paper artifact: "+str(path))
    return path


def _write_json_new(path,obj):
    with Path(path).open("x",encoding="utf-8") as out:
        json.dump(obj,out,sort_keys=True,indent=2,allow_nan=False);out.write("\n")


def _json(path):
    return strict_decoder().decode(_regular_file(Path(path)).read_text())


def _sha(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():raise ValueError("Unsafe original paper artifact")
    digest=sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()


def _digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _plan(root):
    root=Path(root).expanduser().absolute()
    from .hardware_execution_manifest import manifest
    doc=manifest(root)
    setup=_json(root/"setup.json")
    schedule=campaign_schedule(doc)
    return root,{**schedule,"setup_sha256":_sha(root/"setup.json"),
        "source_revision_sha":doc["source_revision_sha"],
        "research_questions":paper_questions(schedule,setup["protocol_coverage"]),
        "source_coverage_blockers":setup["protocol_coverage"]["source_coverage_blockers"]}


def _safe_relative(root,path):
    root=Path(root).resolve();path=Path(path).absolute()
    if not path.is_relative_to(root):raise ValueError("Artifact outside paper root")
    current=root
    for part in path.relative_to(root).parts:
        current=current/part
        if current.is_symlink():raise ValueError("Symlink in original paper artifact")
    return str(path.relative_to(root))


def _arg(stage,name):
    argv=stage.get("argv") or []
    return argv[argv.index(name)+1] if name in argv else None


def _artifacts(root,stage):
    """Fingerprint derived report files and prepare receipts, not raw RTL trees."""
    output=_arg(stage,"--report") or _arg(stage,"--output")
    if output:
        dest=Path(output)
        _safe_relative(root,dest)
        if not dest.is_dir():raise ValueError("Missing original derived report directory")
        files=[]
        for p in sorted(dest.rglob("*")):
            _safe_relative(root,p)
            if p.is_file():files.append(p)
            elif not p.is_dir():raise ValueError("Unexpected report artifact")
        if not files:raise ValueError("Empty original report directory")
    elif stage["id"].endswith(".prepare"):
        files=[Path(_arg(stage,"--root"))/"followup.json"]
    else:files=[]
    return {_safe_relative(root,p):_sha(p) for p in files}



def _case_ids(stage,attempt):
    if stage["mode"]!="case":return None
    argv=attempt["argv"] or []
    flags={"--run-reference-task","--run-physical-case","--run-case"}
    return [argv[i+1] for i,v in enumerate(argv) if v in flags]


def _check_result(stage,result,attempt):
    if stage["mode"]=="case":validate_case_result(stage,result,_case_ids(stage,attempt))
    return check_stage_result(stage,result)


def _journal_files(item):
    names=[]
    for p in sorted(item.rglob("*")):
        if p.is_symlink():raise ValueError("Unsafe stage journal file")
        if p.is_file() and p.name!="completed.json":names.append(str(p.relative_to(item)))
        elif not p.is_dir() and p.name!="completed.json":raise ValueError("Unexpected stage journal artifact")
    return {n:_sha(item/n) for n in names}


def _journal(root,schedule):
    journal=root/"paper_campaign_journal"
    if journal.is_symlink():raise ValueError("Unsafe paper journal")
    if not journal.exists():return journal,{},[]
    if not journal.is_dir():raise ValueError("Unsafe paper journal")
    if _json(journal/"plan.json")!=schedule:raise ValueError("Original paper campaign registration changed")
    by_id={s["id"]:s for s in schedule["stages"]};complete={};blocked=[]
    for item in sorted(journal.iterdir()):
        if item.name=="plan.json":continue
        if item.name not in by_id or item.is_symlink() or not item.is_dir():
            raise ValueError("Unexpected original stage journal")
        if not (item/"completed.json").is_file():
            blocked.append(item.name);continue
        receipt=_json(item/"completed.json")
        stage=by_id[item.name]
        if receipt["stage"]!=stage["id"] or receipt["stage_sha256"]!=_digest(stage):
            raise ValueError("Original stage receipt differs from registration")
        result_path=receipt.get("result_path","result.json")
        import re
        if result_path!="result.json" and not re.fullmatch(r"recovery_[0-9]{6}/result.json",result_path):
            raise ValueError("Unknown stage result path")
        attempt=_json(item/"attempt.json")
        if attempt!=_registered_attempt(stage)[0]:
            raise ValueError("Original stage attempt differs from registered command or budget")
        if any(receipt.get(k)!=v for k,v in attempt.items()):
            raise ValueError("Original stage authorization differs")
        if receipt["journal_files_sha256"]!=_journal_files(item):
            raise ValueError("Original stage journal changed")
        if receipt["artifacts_sha256"]!=_artifacts(root,stage):
            raise ValueError("Original derived paper artifacts changed")
        result=_json(item/result_path)
        _,_,skipped=_registered_attempt(stage)
        if skipped is not None and result!=skipped:
            raise ValueError("Original skipped-stage result differs from registration")
        if receipt["limitations"]!=_check_result(stage,result,attempt):
            raise ValueError("Original stage coverage classification changed")
        complete[stage["id"]]=receipt
    for ident in complete:
        if not set(by_id[ident]["requires"])<=set(complete):
            raise ValueError("Completed stage lacks original prerequisite receipt")
    if any(by_id[i]["block"]=="full" for i in complete) and any(
            s["block"]=="smoke" and s["id"] not in complete for s in schedule["stages"]):
        raise ValueError("Completed full stage lacks the complete original smoke block")
    return journal,complete,blocked


def _resolve(stage):
    """All source-ready prepared cases; no result-dependent replacement."""
    budget=stage["max_hls_calls"]+stage["max_vivado_calls"]
    mode=stage["mode"]
    if mode=="unavailable":
        return None,0,{"status":"UNAVAILABLE_REGISTERED_SLOT","reason":stage["reason"]}
    if mode=="case":
        if "registered_case_ids" in stage:ids=stage["registered_case_ids"]
        else:
            doc=_json(Path(_arg(stage,"--root"))/"followup.json")
            ids=[r["id"] for r in doc["physical_cases"] if r["prepared"]]
        if not ids:return None,0,{"status":"NO_PREPARED_CASES_NO_NATIVE_CALL","registered_maximum":budget}
        return stage_argv(stage,authorize=len(ids),case=ids),len(ids),None
    if mode=="phase":return stage_argv(stage,authorize=budget),budget,None
    return stage_argv(stage),0,None


def _invoke(dest,command,skipped,ident):
    with (dest/"stdout.log").open("x",encoding="utf-8") as out,(dest/"stderr.log").open("x",encoding="utf-8") as err:
        if command is not None:
            result=subprocess.run([sys.executable,*command],stdout=out,stderr=err,check=False)
            if result.returncode!=0:raise RuntimeError(f"Original stage failed ({result.returncode}): {ident}; preserve logs and evidence")
    return skipped if skipped is not None else read_final_json(dest/"stdout.log")


def _registered_attempt(stage):
    command,authorized,skipped=_resolve(stage)
    attempt={"stage":stage["id"],"stage_sha256":_digest(stage),"argv":command,
             "registered_max_hls_calls":stage["max_hls_calls"],"registered_max_vivado_calls":stage["max_vivado_calls"],
             "authorized_hls_calls":authorized if stage["max_hls_calls"] else 0,
             "authorized_vivado_calls":authorized if stage["max_vivado_calls"] else 0}
    return attempt,authorized,skipped


def _execute(root,journal,stage):
    attempt,authorized,skipped=_registered_attempt(stage)
    command=attempt["argv"]
    dest=journal/stage["id"];dest.mkdir(exist_ok=False)
    _write_json_new(dest/"attempt.json",attempt)
    print(f"Paper stage {stage['id']} (authorized {authorized} native calls); logs: {dest}",file=sys.stderr,flush=True)
    result=_invoke(dest,command,skipped,stage["id"])
    limitations=_check_result(stage,result,attempt)
    _write_json_new(dest/"result.json",result)
    receipt={**attempt,"limitations":limitations,"journal_files_sha256":_journal_files(dest),
             "artifacts_sha256":_artifacts(root,stage),"status":"ORIGINAL_RUNNER_COMPLETED",
             "receipt_is_not_independent_scientific_audit":True}
    publish_json_new(dest/"completed.json",receipt,staging_root=root)
    return receipt


def status(root):
    root,schedule=_plan(root)
    _,complete,blocked=_journal(root,schedule)
    return {**schedule,"completed_stage_ids":sorted(complete),"blocked_attempted_stages":blocked,
        "remaining_block_maxima":remaining_block_maxima(schedule,complete),
        "journal_is_not_independent_scientific_audit":True}


def _launch_tools(root,schedule,complete):
    """Resolve the actual registered executable names without invoking tools.

    A located executable is not a version, licence or native qualification.
    Unavailable external slots require no tool. All Vitis paths derive from
    the same original registered plans, including transfer/external sources.
    """
    required={};plan_cache={}
    for stage in schedule["stages"]:
        if stage["id"] in complete or stage["mode"]=="unavailable":continue
        if stage["max_hls_calls"]:
            plan=_arg(stage,"--plan-file")
            if plan is None:
                base=Path(_arg(stage,"--root"))
                parts=stage["id"].split(".")
                registration="transfer.json" if "transfer" in parts else "external.json" if "external" in parts else None
                if registration is None:raise ValueError("Missing original HLS plan for "+stage["id"])
                plan=_json(base/registration)["source_plan"]
            if plan not in plan_cache:plan_cache[plan]=_json(Path(plan))["options"]["vitis"]
            executable=plan_cache[plan]
            required.setdefault(("vitis_hls",executable),[]).append(stage["id"])
        if stage["max_vivado_calls"]:
            executable=_arg(stage,"--vivado") or "vivado"
            required.setdefault(("vivado",executable),[]).append(stage["id"])
    rows=[]
    for (tool,executable),ids in sorted(required.items()):
        found=shutil.which(executable)
        rows.append({"tool":tool,"registered_executable":executable,
                     "resolved_executable":str(Path(found).resolve()) if found else None,
                     "required_by_stages":ids})
    return rows


def _require_launch_tools(root,schedule,complete,stages):
    ids={s["id"] for s in stages}
    if not ids:return
    tools=_launch_tools(root,schedule,complete)
    missing=[t["registered_executable"] for t in tools
             if ids.intersection(t["required_by_stages"]) and not t["resolved_executable"]]
    if missing:raise ValueError("Required executable not found before original stage allocation: "+", ".join(missing))


def launch_info(root):
    root,schedule=_plan(root)
    _,complete,blocked=_journal(root,schedule)
    stage=None if blocked else next_stage(schedule,complete)
    tools=_launch_tools(root,schedule,complete)
    return {"schema":SCHEMA,"status":"INTERRUPTED_STAGE_REQUIRES_RECONCILIATION" if blocked else
            "ALL_STAGES_JOURNALED" if stage is None else "NEXT_STAGE_REGISTERED",
            "source_revision_sha":schedule["source_revision_sha"],
            "completed_stages":len(complete),"registered_stages":len(schedule["stages"]),
            "blocked_attempted_stages":blocked,"next_stage":stage,
            "remaining_block_maxima":remaining_block_maxima(schedule,complete),
            "tool_paths":tools,"all_remaining_tool_paths_found":all(t["resolved_executable"] for t in tools),
            "current_free_bytes":shutil.disk_usage(root).free,
            "source_coverage_blockers":schedule["source_coverage_blockers"],
            "native_calls_by_launch_info":0,"native_launches_authorized":False,
            "version_licence_and_native_qualification_checked":False}


def _capacity(root,schedule,complete):
    from .hardware_paper_capacity import smoke_measurements
    from ..evaluation.hardware_paper_capacity import project_paper
    measurements=smoke_measurements(root,schedule,complete)
    result=project_paper(schedule,complete,measurements,free_bytes=shutil.disk_usage(root).free)
    return {**result,"source_smoke_stage_journal_revalidated":True,"raw_native_evidence_reaudited_by_projection":False}


def capacity(root):
    root,schedule=_plan(root)
    _,complete,blocked=_journal(root,schedule)
    if blocked:raise ValueError("Resolve interrupted original stages before capacity projection")
    return _capacity(root,schedule,complete)


def _check_remaining_capacity(root,schedule,complete):
    projection=_capacity(root,schedule,complete)
    if not projection["known_floor_fits_current_free_storage"]:
        raise ValueError("Insufficient combined smoke-derived free disk for remaining paper campaign")
    if _json(root/"setup.json")["comprehensive_requested"] and not projection["complete_capacity_estimate"]:
        raise ValueError("Comprehensive paper campaign has unprojected native stages")
    print(json.dumps({"paper_capacity_before_full_work":projection},sort_keys=True),file=sys.stderr,flush=True)


def _ensure_journal(root,journal,schedule):
    if not journal.exists():
        journal.mkdir(exist_ok=False)
        publish_json_new(journal/"plan.json",schedule,staging_root=root)


def run_next(root,ident,*,hls_max,vivado_max):
    """One exact registered stage, same immutable journal and full smoke gate."""
    root,schedule=_plan(root)
    with exclusive_job(root/"paper_campaign_journal","paper_block"):
        journal,complete,blocked=_journal(root,schedule)
        if blocked:
            raise ValueError("Interrupted original stage requires explicit investigation; no automatic retry: "+", ".join(blocked))
        stage=admit_next(schedule,complete,ident=ident,hls_max=hls_max,vivado_max=vivado_max)
        _require_launch_tools(root,schedule,complete,[stage])
        if stage["block"]=="full":_check_remaining_capacity(root,schedule,complete)
        _ensure_journal(root,journal,schedule)
        receipt=_execute(root,journal,stage)
        complete[ident]=receipt
        upcoming=next_stage(schedule,complete)
        return {"schema":SCHEMA,"status":"ONE_REGISTERED_STAGE_COMPLETED","stage":ident,
                "authorized_hls_calls":receipt["authorized_hls_calls"],
                "authorized_vivado_calls":receipt["authorized_vivado_calls"],
                "next_stage":upcoming,"remaining_block_maxima":remaining_block_maxima(schedule,complete),
                "other_stages_launched":False,"no_automatic_retry":True,
                "journal_is_not_independent_scientific_audit":True}


def run_block(root,block,*,hls_max,vivado_max):
    root,schedule=_plan(root)
    # A single foreground block owner; direct underlying commands retain
    # their existing individual admission and immutable-case checks.
    with exclusive_job(root/"paper_campaign_journal","paper_block"):
        return _run_block_locked(root,schedule,block,hls_max=hls_max,vivado_max=vivado_max)


def _run_block_locked(root,schedule,block,*,hls_max,vivado_max):
    journal,complete,blocked=_journal(root,schedule)
    if blocked:raise ValueError("Interrupted original stage requires explicit investigation; no automatic retry: "+", ".join(blocked))
    pending=admit_block(schedule,block,complete,hls_max=hls_max,vivado_max=vivado_max)
    _require_launch_tools(root,schedule,complete,pending)
    if block=="full" and pending:_check_remaining_capacity(root,schedule,complete)
    _ensure_journal(root,journal,schedule)
    for stage in pending:
        if not set(stage["requires"])<=set(complete):raise ValueError("Missing original stage prerequisite")
        complete[stage["id"]]=_execute(root,journal,stage)
    return {"schema":SCHEMA,"status":"BLOCK_RUNNERS_COMPLETED","block":block,
            "completed_stages":len(pending),"authorized_hls_upper_bound":hls_max,"authorized_vivado_upper_bound":vivado_max,
            "hls_calls_authorized_this_block":sum(complete[s["id"]]["authorized_hls_calls"] for s in pending),
            "vivado_calls_authorized_this_block":sum(complete[s["id"]]["authorized_vivado_calls"] for s in pending),
            "journal_is_not_independent_scientific_audit":True,"no_automatic_retry":True}





def run_all(root,output,*,hls_max,vivado_max):
    """One explicit foreground paper run, never bypassing smoke/capacity gates."""
    root,schedule=_plan(root)
    with exclusive_job(root/"paper_campaign_journal","paper_block"):
        output=fresh_bundle(root,output,schedule)
        _,complete,blocked=_journal(root,schedule)
        if blocked:raise ValueError("Interrupted original stage requires explicit investigation; no automatic retry: "+", ".join(blocked))
        maxima=admit_all(schedule,complete,hls_max=hls_max,vivado_max=vivado_max)
        _require_launch_tools(root,schedule,complete,[s for s in schedule["stages"] if s["id"] not in complete])
        results=[]
        for block in ("smoke","full"):
            # _run_block_locked independently revalidates the original journal
            # and checks the mandatory smoke barrier and capacity before full.
            results.append(_run_block_locked(root,schedule,block,hls_max=maxima[block]["hls"],vivado_max=maxima[block]["vivado"]))
        bundle=_collect(root,output,verified=True)
        return {"schema":SCHEMA,"status":"PAPER_CAMPAIGN_COMPLETED_VERIFIED_BUNDLE",
                "blocks":results,"authorized_remaining_hls_max":hls_max,
                "authorized_remaining_vivado_max":vivado_max,"verified_bundle":str(output),
                "bundle_manifest_sha256":_sha(output/"paper_results_manifest.json"),
                "receipt_backed_native_accounting":bundle["receipt_backed_native_accounting"],
                "no_automatic_retry":True}


def reconcile_stage(root,ident):
    """Explicit zero-call recovery of a previously attempted phase/audit.

    The original failed attempt is retained. The downstream zero-call phase
    runner independently replays completed jobs and rejects remaining native
    work; capacity/audit commands are read-only. No native case retry.
    """
    root,schedule=_plan(root)
    with exclusive_job(root/"paper_campaign_journal","paper_block"):
        journal,complete,blocked=_journal(root,schedule)
        if ident not in blocked:raise ValueError("Expected an interrupted registered stage")
        stage=next(s for s in schedule["stages"] if s["id"]==ident)
        if not set(stage["requires"])<=set(complete):raise ValueError("Missing original prerequisite stage")
        argv=stage.get("argv") or []
        if stage["mode"]=="phase" and ("--run-phase" in argv or "--run-smoke" in argv):
            command=stage_argv(stage,authorize=0)
        elif stage["mode"]=="case" or (stage["mode"]=="phase" and ("--run-job" in argv or "--run-case" in argv)):
            command=["-m","rl_environment.experiments.hardware_paper_stage_recovery","--root",str(root),"--stage-id",ident]
        elif stage["mode"]=="read_only":
            # Existing derived outputs are independently audited, never overwritten.
            output=_arg(stage,"--report") or _arg(stage,"--output") or (_arg(stage,"--root") if ident.endswith(".prepare") else None)
            if output and (Path(output).exists() or Path(output).is_symlink()):
                command=["-m","rl_environment.experiments.hardware_paper_stage_recovery","--root",str(root),"--stage-id",ident]
            else:command=stage_argv(stage)
        else:raise ValueError("This stage does not support zero-call journal reconciliation")
        dest=journal/ident;attempt=_json(dest/"attempt.json")
        if attempt!=_registered_attempt(stage)[0] or (dest/"completed.json").exists():
            raise ValueError("Original attempt provenance differs or partial completion receipt exists")
        # Every explicit attempt is create-only; earlier failed logs remain.
        index=0
        while (dest/f"recovery_{index:06d}").exists() or (dest/f"recovery_{index:06d}").is_symlink():index+=1
        recovery=dest/f"recovery_{index:06d}";recovery.mkdir(exist_ok=False)
        _write_json_new(recovery/"attempt.json",{"stage":ident,"argv":command,"native_calls_authorized":0})
        result=_invoke(recovery,command,None,ident)
        limitations=_check_result(stage,result,attempt)
        _write_json_new(recovery/"result.json",result)
        receipt={**attempt,"result_path":f"{recovery.name}/result.json","limitations":limitations,
            "journal_files_sha256":_journal_files(dest),"artifacts_sha256":_artifacts(root,stage),
            "status":"ORIGINAL_RUNNER_COMPLETED","zero_call_reconciliation":True,
            "receipt_is_not_independent_scientific_audit":True}
        publish_json_new(dest/"completed.json",receipt,staging_root=root)
        return {"schema":SCHEMA,"status":"STAGE_RECONCILED_WITH_ZERO_NATIVE_CALLS","stage":ident}


def verify_results(root):
    root,schedule=_plan(root)
    with exclusive_job(root/"paper_campaign_journal","paper_block"):
        journal,complete,blocked=_journal(root,schedule)
        if blocked:raise ValueError("Resolve interrupted original stages before paper verification")
        from .hardware_paper_verification import verify_completed
        return verify_completed(root,schedule,journal,complete)


def collect(root,output,*,verified=False):
    root=Path(root).expanduser().absolute()
    with exclusive_job(root/"paper_campaign_journal","paper_block"):
        return _collect(root,output,verified=verified)


def _collect(root,output,*,verified=False):
    """Create-only index + copies of original audited reports; no vendor calls.

    Verified mode regenerates result-stage audits before collection. Otherwise
    every derived artifact is hash-bound to its successful original report stage.
    """
    root,schedule=_plan(root)
    journal,complete,blocked=_journal(root,schedule)
    if blocked or set(complete)!={s["id"] for s in schedule["stages"]}:
        raise ValueError("All registered stages must finish before paper collection")
    output=fresh_bundle(root,output,schedule)
    verification=None;accounting=None
    if verified:
        from .hardware_paper_verification import verify_completed
        verification=verify_completed(root,schedule,journal,complete)
        from .hardware_paper_native_ledger import native_ledger
        native_rows,native_stages,accounting=native_ledger(root,schedule,complete)
    questions=[]
    for q in schedule["research_questions"]:
        limits=[{"stage":s,"limitation":v} for s in q["result_stages"] for v in complete[s]["limitations"]]
        questions.append({**q,"limitations":limits,"status":
            "NOT_FULLY_REGISTERED" if not q["registration_complete"] else
            "RESULTS_AVAILABLE_WITH_LIMITATIONS" if limits else "AUDITED_STAGE_RESULTS_AVAILABLE_NOT_SUPERIORITY"})
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent,prefix=".paper-results-") as tmp:
        stage=Path(tmp)/"bundle";stage.mkdir()
        artifacts={}
        for ident,receipt in sorted(complete.items()):
            # Copy final typed results and derived report files. Never copy
            # raw model weights, synthesis projects, or other private inputs.
            target=stage/"stages"/ident;target.mkdir(parents=True)
            shutil.copyfile(journal/ident/receipt.get("result_path","result.json"),target/"result.json")
            for rel,digest in receipt["artifacts_sha256"].items():
                dest=stage/"reports"/rel;dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():
                    if _sha(dest)!=digest:raise ValueError("Conflicting report artifact")
                else:shutil.copyfile(root/rel,dest)
                if _sha(dest)!=digest:raise ValueError("Copied paper artifact changed")
            artifacts[ident]={"stage_result":"stages/"+ident+"/result.json","original_report_artifacts":receipt["artifacts_sha256"],
                              "limitations":receipt["limitations"]}
        from ..evaluation.hardware_paper_tables import csv_new,physical_rows,evidence_rows,stage_budget_rows
        physical=[];sweeps=[];references=[]
        for item in schedule["stages"]:
            ident=item["id"]
            if ident.endswith(".audit") and ("followup" in ident.split(".") or "hybrid_physical" in ident.split(".")):
                prefix=ident.rsplit(".",1)[0]
                result=_json(stage/artifacts[ident]["stage_result"])
                prepared=_json(stage/artifacts[prefix+".prepare"]["stage_result"])
                a,b,c=physical_rows(ident,result,prepared);physical.extend(a);sweeps.extend(b);references.extend(c)
        csv_new(stage/"paper_evidence_index.csv",evidence_rows(questions,artifacts))
        csv_new(stage/"paper_stage_budget_ledger.csv",stage_budget_rows(schedule,complete))
        csv_new(stage/"paper_physical_cases.csv",physical)
        csv_new(stage/"paper_routed_clock_sweeps.csv",sweeps)
        csv_new(stage/"paper_reference_cases.csv",references)
        if verification is not None:
            _write_json_new(stage/"paper_independent_verification.json",verification)
            csv_new(stage/"paper_native_invocations.csv",native_rows)
            csv_new(stage/"paper_native_stage_costs.csv",native_stages)
            _write_json_new(stage/"paper_native_accounting.json",accounting)
        summary={"schema":SCHEMA,"source_revision_sha":schedule["source_revision_sha"],"setup_sha256":schedule["setup_sha256"],
                 "status":"REGISTERED_RUNNERS_COMPLETED_RESULTS_INDEXED","research_questions":questions,"artifacts":artifacts,
                 "source_coverage_blockers":schedule["source_coverage_blockers"],
                 "registered_maxima":schedule["block_maxima"],
                 "authorized_hls_calls":sum(r["authorized_hls_calls"] for r in complete.values()),
                 "authorized_vivado_calls":sum(r["authorized_vivado_calls"] for r in complete.values()),
                 "paper_table_files":["paper_evidence_index.csv","paper_stage_budget_ledger.csv","paper_physical_cases.csv",
                                      "paper_routed_clock_sweeps.csv","paper_reference_cases.csv"],
                 "native_calls_by_collection":0,"original_audited_reports_reused":True,
                 "raw_native_evidence_reaudited_by_collection":verification is not None,
                 "independent_result_stage_verification":verification is not None,
                 "receipt_backed_native_accounting":accounting,
                 "native_accounting_files":["paper_native_invocations.csv","paper_native_stage_costs.csv","paper_native_accounting.json"] if accounting is not None else [],
                 "verification_scope":"registered_result_stage_audits" if verification is not None else "original_report_hashes_only",
                 "statistical_superiority_claimed":False,
                 "files_sha256":{str(p.relative_to(stage)):_sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}}
        _write_json_new(stage/"paper_results_manifest.json",summary)
        if output.exists() or output.is_symlink():raise FileExistsError("Paper results output appeared")
        stage.rename(output)
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",required=True)
    modes=p.add_mutually_exclusive_group(required=True);modes.add_argument("--plan",action="store_true");modes.add_argument("--status",action="store_true")
    modes.add_argument("--launch-info",action="store_true");modes.add_argument("--run-next",metavar="STAGE_ID");modes.add_argument("--run-block",choices=("smoke","full"));modes.add_argument("--run-all",metavar="FRESH_VERIFIED_BUNDLE");modes.add_argument("--collect");modes.add_argument("--collect-verified");modes.add_argument("--verify-results",action="store_true");modes.add_argument("--reconcile-stage");modes.add_argument("--capacity",action="store_true")
    p.add_argument("--authorize-hls-max",type=int);p.add_argument("--authorize-vivado-max",type=int)
    a=p.parse_args(argv)
    try:
        if a.run_all:
            result=run_all(a.root,a.run_all,hls_max=a.authorize_hls_max,vivado_max=a.authorize_vivado_max)
        elif a.run_next:
            result=run_next(a.root,a.run_next,hls_max=a.authorize_hls_max,vivado_max=a.authorize_vivado_max)
        elif a.run_block:
            result=run_block(a.root,a.run_block,hls_max=a.authorize_hls_max,vivado_max=a.authorize_vivado_max)
        else:
            if a.authorize_hls_max is not None or a.authorize_vivado_max is not None:raise ValueError("Plan/status/collection authorize zero native calls")
            result=_plan(a.root)[1] if a.plan else status(a.root) if a.status else launch_info(a.root) if a.launch_info else reconcile_stage(a.root,a.reconcile_stage) if a.reconcile_stage else capacity(a.root) if a.capacity else verify_results(a.root) if a.verify_results else collect(a.root,a.collect_verified or a.collect,verified=bool(a.collect_verified))
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
        print(f"Paper campaign stopped: {exc}",file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
