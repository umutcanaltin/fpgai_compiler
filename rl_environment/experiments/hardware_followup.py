"""Separate prospective reference and routed OOC follow-up.

All original study jobs and tool identities must audit before selection.
Never mutate original cases. No native execution without explicit exact-case
batch authorization. Unavailable selections are retained without replacement.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from math import isfinite

from .hardware_experiment import _rebuild, _full_acceptance, audit_job, _case_tool_identity, _check_full_launch
from .hardware_campaign import _environment, _regular_file, _read_jsonl, _write_json_new
from ..evaluation.hardware_followup_selection import select_trial, routed_periods, summarize_routed_clock_sweep
from ..evaluation.hardware_case_batch import authorized_case_ids, assert_fresh_physical
from ..evaluation.hardware_physical_outcomes import FAILED_ATTEMPT,validate_attempt
from ..evaluation.hardware_paper_verification import file_sha
from ..infrastructure.hardware_native import execute_native_case, audit_native_case, planned_case
from ..environments.hardware_gym import _validated_native_result
from fpgai_research.toolchains.vivado.project import make_vivado_tcl
from fpgai_research.toolchains.vivado.rtl_inputs import inventory_vitis_rtl, compare_staged_roms
from fpgai_research.toolchains.vivado.runner import run_vivado
from fpgai_research.toolchains.vivado.report import parse_vivado_reports
from fpgai_research.toolchains.vivado.strict_timing import parse_internal_timing
from fpgai_research.experiments.results import _attested, _native_tool_identity

SCHEMA="fpgai-research/rl-followup/v1"
RTL=Path("fpgai_hls_project/solution1/syn/verilog")
SOURCE_FILES=("model.cpp","tb.cpp","manifest.json")


def _sha(path):
    return sha256(_regular_file(Path(path)).read_bytes()).hexdigest()


def _audited_full(saved):
    tasks=_rebuild(saved)
    if saved["options"]["profile"]!="full":
        raise ValueError("Follow-up requires full profile")
    acceptance=_full_acceptance(saved,tasks)
    by_id={}
    for job in saved["jobs"]:
        verdict=audit_job(job,tasks)
        if verdict["status"]!="AUDITED_COMPLETE":
            raise ValueError("Full cohort must independently complete before follow-up")
        trials=_read_jsonl(Path(job["root"])/"trials.jsonl")
        if _case_tool_identity(trials)!=acceptance["tool_identity"]:
            raise ValueError("Original job Vitis identity differs from smoke")
        by_id[job["id"]]=trials
    return tasks,acceptance,by_id


def _digest(saved):
    return sha256(json.dumps(saved,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _selections(saved,tasks,by_id):
    registration=saved["registered_followup"]
    index={t.id:t for t in tasks}
    rows=[]
    frequency=saved["options"]["reward_mode"]=="dense_frequency"
    for task_id in registration["physical_task_ids"]:
        task=index[task_id]
        for method in registration["physical_methods"]:
            job=f"s{registration['physical_seed']}_{method}_test"
            group=[r for r in by_id[job] if r["task_id"]==task_id]
            budget=next(j["plan"]["original_vitis_calls_per_episode"] for j in saved["jobs"] if j["id"]==job)
            if len(group)!=budget:
                raise ValueError("Incomplete original physical selection episode")
            selected=select_trial(group,frequency=frequency)
            base={"id":f"{task_id}__{method}","task_id":task_id,"method":method,
                  "job":job,"part":task.part,"selected_original_case":None,"prepared":False}
            if selected is None:
                rows.append({**base,"status":"NO_QUALIFIED_HLS_CASE_NO_REPLACEMENT"});continue
            src=Path(selected["native_case"])
            row={**base,"selected_original_case":str(src),"original_state_sha256":selected["native_state_sha256"],
                 "original_qualified_hls_latency_ns":selected["qualified_latency_ns"],
                 "original_hls_requested_clock_ns":selected["requested_clock_ns"],"step":selected["step"]}
            periods=routed_periods(selected["requested_clock_ns"]) if frequency else [selected["requested_clock_ns"]]
            try:
                inv=_attested(src/"vitis_invocation.json","vitis_hls",src/"run_hls.tcl",src/"model.cpp",src/"tb.cpp")
                inventory=inventory_vitis_rtl(src)
                if (not _native_tool_identity(inv,"vitis_hls") or not inventory["rtl_sha256"]
                    or inv["rtl_output_sha256"]!=inventory["rtl_sha256"]
                    or inv["rom_output_sha256"]!=inventory["rom_sha256"]):
                    raise ValueError("Original RTL/ROM differs from Vitis attestation")
                source_hashes={n:_sha(src/n) for n in SOURCE_FILES}
                invocation_hash=_sha(src/"vitis_invocation.json")
                ready={"prepared":True,"status":"SOURCE_READY_NOT_ROUTED",
                       "source_sha256":source_hashes,"original_invocation_sha256":invocation_hash,
                       "rtl_inventory":inventory}
            except (OSError,ValueError,TypeError,KeyError) as error:
                ready={"prepared":False,"status":"ORIGINAL_RTL_UNAVAILABLE_NO_REPLACEMENT","reason":str(error)}
            for period in periods:
                ident=f"{row['id']}__p{round(period*100):04d}" if frequency else row["id"]
                candidate={**row,**ready,"id":ident,"clock_ns":period}
                if candidate["prepared"]:
                    tcl=make_vivado_tcl(part=task.part,clock_ns=period,strict_internal_timing=True)
                    candidate["vivado_tcl_sha256"]=sha256(tcl.encode()).hexdigest()
                rows.append(candidate)
    return rows


def _verify_inputs(dest,row):
    if dest.is_symlink() or not dest.is_dir():
        raise ValueError("Unsafe physical case root")
    if any(_sha(dest/n)!=d for n,d in row["source_sha256"].items()):
        raise ValueError("Staged original source changed")
    if inventory_vitis_rtl(dest)!=row["rtl_inventory"] or _sha(dest/"vivado"/"run_vivado.tcl")!=row["vivado_tcl_sha256"]:
        raise ValueError("Staged RTL/ROM/Tcl changed")


def _stage_physical(stage,row):
    if not row["prepared"]:return
    src=Path(row["selected_original_case"]);dest=stage/"physical"/row["id"]
    (dest/RTL).mkdir(parents=True)
    vd=dest/"vivado";vd.mkdir()
    for n in SOURCE_FILES:shutil.copyfile(src/n,dest/n)
    inventory=row["rtl_inventory"]
    for n in (*inventory["rtl_sha256"],*inventory["rom_sha256"]):shutil.copyfile(src/RTL/n,dest/RTL/n)
    for n in inventory["rom_sha256"]:shutil.copyfile(src/RTL/n,vd/n)
    (vd/"run_vivado.tcl").write_text(make_vivado_tcl(part=row["part"],clock_ns=row["clock_ns"],strict_internal_timing=True))
    _verify_inputs(dest,row)
    if not compare_staged_roms(vd,inventory["rom_sha256"])["matches_original_roms"]:
        raise ValueError("Staged ROM payload differs from original")


def prepare(saved,root):
    root=Path(root).expanduser().absolute()
    if root.exists() or root.is_symlink() or root.resolve().is_relative_to(Path(saved["root"]).resolve()):
        raise ValueError("Follow-up requires a fresh root outside the immutable native study")
    tasks,_,by_id=_audited_full(saved)
    rows=_selections(saved,tasks,by_id)
    root.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=root.parent,prefix=".rl-followup-") as tmp:
        stage=Path(tmp)/"followup";stage.mkdir()
        for row in rows:_stage_physical(stage,row)
        result={"schema":SCHEMA,"plan_sha256":_digest(saved),"source_revision_sha":saved["source_revision_sha"],
                "registered_followup":saved["registered_followup"],"physical_cases":rows,
                "reference_tasks":saved["registered_followup"]["reference_task_ids"],
                "native_calls_by_prepare":0,"physical_ready_count":sum(r["prepared"] for r in rows)}
        _write_json_new(stage/"followup.json",result)
        if root.exists() or root.is_symlink():raise FileExistsError("Follow-up root appeared during preparation")
        stage.rename(root)
    return result


def _load(saved,root):
    root=Path(root).expanduser().absolute()
    tasks,acceptance,by_id=_audited_full(saved)
    doc=json.loads(_regular_file(root/"followup.json").read_text())
    if (doc.get("schema")!=SCHEMA or doc["plan_sha256"]!=_digest(saved)
        or doc["registered_followup"]!=saved["registered_followup"]
        or doc["reference_tasks"]!=saved["registered_followup"]["reference_task_ids"]
        or doc["physical_cases"]!=_selections(saved,tasks,by_id)):
        raise ValueError("Original follow-up plan or selected evidence changed")
    return root,doc,tasks,acceptance


def _reference_environment(task,saved,root):
    return _environment(task,root=root/"source_only_reference",calls_per_episode=1,native=False,
        vitis=saved["options"]["vitis"],timeout=saved["options"]["timeout"],
        clock_regime="fixed",reward_mode="best_improvement",
        reward_reference_ns=saved["options"]["reward_reference_ns"])


def _audit_reference(case,task,saved,acceptance):
    env=_reference_environment(task,saved,case.parent)
    try:
        row=audit_native_case(case,env.initial,env.samples)
        _validated_native_result(row,case=case,state=env.initial,plan=planned_case(env.initial,env.samples))
        if _case_tool_identity([{"native_case":str(case)}])!=acceptance["tool_identity"]:
            raise ValueError("Reference Vitis identity differs from accepted smoke")
        return {"task_id":task.id,"status":"AUDITED_REFERENCE","qualified":row["qualified"],
                "qualified_latency_ns":row["hls_estimated_latency_ns"],"audit":row,"included_in_learning_budget":False}
    finally:env.close()


def run_reference_batch(saved,root,ids,authorize):
    ids=authorized_case_ids(ids,authorize)
    root,doc,tasks,acceptance=_load(saved,root)
    authorized_case_ids(ids,authorize,registered=doc["reference_tasks"])
    by_id={t.id:t for t in tasks}
    for ident in ids:
        case=root/"reference"/ident
        if case.exists() or case.is_symlink():raise FileExistsError("Reference case already attempted; no retry")
    if (root/"reference").is_symlink():raise ValueError("Unsafe reference root")
    _check_full_launch(acceptance,vitis=saved["options"]["vitis"],root=root,calls=authorize)
    result=[]
    for ident in ids:
        task=by_id[ident];case=root/"reference"/ident
        env=_reference_environment(task,saved,root)
        try:
            execute_native_case(case,env.initial,env.samples,vitis=saved["options"]["vitis"],timeout_seconds=saved["options"]["timeout"])
        finally:env.close()
        result.append(_audit_reference(case,task,saved,acceptance))
    return {"schema":SCHEMA,"completed_reference_cases":result,"authorized_vitis_calls":authorize}


def run_reference(saved,root,ident,authorize):
    return run_reference_batch(saved,root,[ident],authorize)["completed_reference_cases"][0]


def _physical_result(dest,row):
    _verify_inputs(dest,row);vd=dest/"vivado";receipt=vd/"vivado_invocation.json"
    if not receipt.exists():return {"id":row["id"],"status":"ATTEMPT_WITHOUT_RECEIPT" if (vd/".launch.lock").exists() else "PREPARED_NOT_RUN","strict_clean_DRC_E4":False}
    _regular_file(receipt)
    inv=json.loads(receipt.read_text())
    inventory=row["rtl_inventory"]
    if (not _native_tool_identity(inv,"vivado") or
            not compare_staged_roms(vd,inventory["rom_sha256"])["matches_original_roms"]):
        raise ValueError("Original Vivado invocation/RTL/ROM provenance not qualified")
    def original_sha(path):
        if path.is_symlink() or not path.is_file() or path.resolve()!=path.absolute():
            raise ValueError("Unsafe original physical artifact")
        return file_sha(path)
    sources={"model_cpp":original_sha(dest/"model.cpp"),"testbench_cpp":original_sha(dest/"tb.cpp"),
             "tcl":original_sha(vd/"run_vivado.tcl")}
    logs={name:original_sha(vd/"logs"/f"vivado.{name}.log") for name in ("stdout","stderr")}
    reports={}
    for name in ("route_status.rpt","timing_summary.rpt","utilization.rpt","drc.rpt"):
        path=vd/"reports"/name
        if path.exists() or path.is_symlink():reports[name]=original_sha(path)
    outcome=validate_attempt(inv,sources=sources,logs=logs,reports=reports,inventory=inventory,cwd=str(vd.resolve()))
    if outcome==FAILED_ATTEMPT:
        return {"id":row["id"],"status":FAILED_ATTEMPT,"strict_clean_DRC_E4":False,
                "original_hls_estimated_latency_ns":row["original_qualified_hls_latency_ns"],
                "original_hls_requested_clock_ns":row["original_hls_requested_clock_ns"],
                "requested_clock_ns":row["clock_ns"],"validated_routed_requested_frequency_mhz":None,
                "vivado_returncode":inv["returncode"],"vivado_timed_out":inv["timed_out"],
                "vivado_duration_seconds":inv["duration_seconds"],"original_invocation_sha256":_sha(receipt),
                "design_infeasibility_proven":False,"routed_maximum_frequency_proven":False,"board_inference_measured":False}
    result=parse_vivado_reports(vd)
    if (set(result["raw_report_sha256"])!={"route_status.rpt","timing_summary.rpt","utilization.rpt","drc.rpt"}
        or any(inv["fresh_report_sha256"].get(n)!=d for n,d in result["raw_report_sha256"].items())):
        raise ValueError("Physical reports not fresh and complete")
    timing=result["timing"];drc=result["drc"];util=result["utilization"]
    strict_timing=parse_internal_timing((vd/"reports"/"timing_summary.rpt").read_text(),requested_period_ns=row["clock_ns"])
    complete=all(type(util.get(k)) in (int,float) and isfinite(util[k]) and util[k]>=0 for k in ("lut","ff","dsp","bram"))
    strict=bool(complete and result["routed_nets_complete"] and timing["timing_met"] and strict_timing["internal_timing_met"]
                and drc["summary_verified"] and drc["clean"] and drc["violations"]==0)
    return {"id":row["id"],"status":"STRICT_CLEAN_DRC_OOC_E4" if strict else "ROUTED_OBSERVATION_NOT_STRICT_E4",
            "strict_clean_DRC_E4":strict,"original_hls_estimated_latency_ns":row["original_qualified_hls_latency_ns"],
            "original_hls_requested_clock_ns":row["original_hls_requested_clock_ns"],
            "requested_clock_ns":row["clock_ns"],
            "validated_routed_requested_frequency_mhz":1000./row["clock_ns"] if strict else None,
            "routed_maximum_frequency_proven":False,"physical_report":result,"internal_timing":strict_timing,"board_inference_measured":False}


def run_physical_batch(saved,root,ids,authorize,*,vivado="vivado",timeout=14400):
    ids=authorized_case_ids(ids,authorize)
    root,doc,_,_=_load(saved,root)
    lookup={r["id"]:r for r in doc["physical_cases"] if r["prepared"]}
    authorized_case_ids(ids,authorize,registered=lookup)
    for ident in ids:
        _verify_inputs(root/"physical"/ident,lookup[ident])
        assert_fresh_physical(root,ident)
    result=[_launch_prepared(root,lookup[ident],vivado=vivado,timeout=timeout) for ident in ids]
    return {"schema":SCHEMA,"completed_cases":result,"authorized_vivado_calls":authorize}


def run_physical(saved,root,ident,authorize,*,vivado="vivado",timeout=14400):
    return run_physical_batch(saved,root,[ident],authorize,vivado=vivado,timeout=timeout)["completed_cases"][0]


def _launch_prepared(root,row,*,vivado,timeout):
    dest=root/"physical"/row["id"];_verify_inputs(dest,row);vd=assert_fresh_physical(root,row["id"])
    # Strict stable ROM policy; no DRC waiver. Create-only launch marker.
    with (vd/".launch.lock").open("x"):
        run_vivado(dest,executable=vivado,timeout_seconds=timeout)
    return _physical_result(dest,row)


def audit(saved,root):
    root,doc,tasks,acceptance=_load(saved,root);reference=[];physical=[]
    for task in tasks:
        if task.id not in doc["reference_tasks"]:continue
        case=root/"reference"/task.id
        if not case.exists():
            reference.append({"task_id":task.id,"status":"NOT_RUN"});continue
        try:reference.append(_audit_reference(case,task,saved,acceptance))
        except (ValueError,OSError,TypeError,KeyError,RuntimeError) as e:
            reference.append({"task_id":task.id,"status":"NOT_AUDITED","reason":str(e)})
    for row in doc["physical_cases"]:
        if not row["prepared"]:
            physical.append({"id":row["id"],"status":row["status"],"strict_clean_DRC_E4":False});continue
        try:physical.append(_physical_result(root/"physical"/row["id"],row))
        except (ValueError,OSError,TypeError,KeyError,RuntimeError) as e:
            physical.append({"id":row["id"],"status":"NOT_AUDITED","reason":str(e),"strict_clean_DRC_E4":False})
    return {"schema":SCHEMA,"native_calls_by_audit":0,"reference":reference,"physical":physical,
            "strict_clean_DRC_E4_count":sum(r["strict_clean_DRC_E4"] for r in physical),
            "routed_clock_sweep":summarize_routed_clock_sweep(doc["physical_cases"],physical),
            "board_deployment_qualified":False}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan-file",required=True);p.add_argument("--root",required=True)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare",action="store_true");modes.add_argument("--audit",action="store_true")
    modes.add_argument("--run-reference-task",action="append");modes.add_argument("--run-physical-case",action="append")
    p.add_argument("--authorize-calls",type=int)
    p.add_argument("--vivado",default="vivado");p.add_argument("--vivado-timeout",type=int,default=14400)
    a=p.parse_args(argv)
    try:
        saved=json.loads(_regular_file(Path(a.plan_file)).read_text())
        if a.prepare or a.audit:
            if a.authorize_calls is not None:raise ValueError("Preparation/audit authorizes zero vendor calls")
            result=prepare(saved,a.root) if a.prepare else audit(saved,a.root)
        elif a.run_reference_task:
            result=run_reference_batch(saved,a.root,a.run_reference_task,a.authorize_calls)
            if len(a.run_reference_task)==1:result=result["completed_reference_cases"][0]
        else:
            result=run_physical_batch(saved,a.root,a.run_physical_case,a.authorize_calls,vivado=a.vivado,timeout=a.vivado_timeout)
            if len(a.run_physical_case)==1:result=result["completed_cases"][0]
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
        print(f"Follow-up stopped: {type(error).__name__}: {error}",file=sys.stderr);return 2


if __name__=="__main__":
    raise SystemExit(main())
