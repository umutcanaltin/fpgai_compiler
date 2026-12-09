"""Receipt-backed paper-wide native counts, after original result-stage audit.

This inventory is accounting, not an independent synthesis/route qualification.
"""
import json
from pathlib import Path
from math import isfinite,fsum
from ..evaluation.hardware_paper_verification import file_sha


def _inside(root,path):
    path=Path(path).absolute()
    if not path.is_relative_to(root) or path.resolve()!=path:
        raise ValueError("Unsafe original receipt path")
    return path


def _json(root,path):
    p=_inside(root,path)
    if not p.is_file():raise ValueError("Missing original receipt: "+str(p))
    return json.loads(p.read_text())


def _arg(argv,flag):
    return argv[argv.index(flag)+1] if flag in argv else None


def _paths(root,stage,receipt):
    """Resolve the exact original jobs/cases of one completed native stage."""
    ident=stage["id"];parts=ident.split(".");argv=stage.get("argv") or []
    h=receipt["authorized_hls_calls"];v=receipt["authorized_vivado_calls"]
    if any(type(n) is not int or n<0 for n in (h,v)) or h>stage["max_hls_calls"] or v>stage["max_vivado_calls"] or h and v:
        raise ValueError("Invalid original stage authorization")
    if not h+v:
        if stage["mode"]=="phase" and stage["max_hls_calls"]:raise ValueError("Missing registered native phase authorization")
        return []
    base=_arg(argv,"--root");planfile=_arg(argv,"--plan-file")
    if stage["mode"]=="case":
        actual=receipt["argv"] or []
        flag="--run-reference-task" if h else "--run-case" if "hybrid_physical" in parts else "--run-physical-case"
        ids=[actual[i+1] for i,value in enumerate(actual) if value==flag]
        if len(set(ids))!=len(ids) or len(ids)!=h+v:raise ValueError("Original admitted case count differs")
        return [("vitis_hls",Path(base)/"reference"/i/"vitis_invocation.json") if h else
                ("vivado",Path(base)/"physical"/i/"vivado"/"vivado_invocation.json") for i in ids]
    if stage["mode"]!="phase" or not h:raise ValueError("Unexpected registered native stage")
    if "external" in parts and "--run-case" in argv:
        if h!=1:raise ValueError("External case budget differs")
        return [("vitis_hls",Path(base)/_arg(argv,"--run-case")/"native.json")]
    if "transfer" in parts and "--run-job" in argv:
        saved=_json(root,Path(base)/"transfer.json")
        job=next(j for j in saved["jobs"] if j["id"]==_arg(argv,"--run-job"))
        jobs=[(Path(job["root"]),job["plan"]["planned_max_original_vitis_calls"])]
    else:
        plan=_json(root,planfile)
        phase=_arg(argv,"--run-phase")
        if "warm" in parts or "family" in parts:
            reg=plan["registered_warm_start" if "warm" in parts else "registered_family_transfer"]
            key=("macro_training_jobs" if "warm" in parts else "training_jobs") if phase=="train" else ("jobs" if "warm" in parts else "evaluation_jobs")
            jobs=[(Path(base)/j["id"],j["native_calls"]) for j in reg[key]]
        else:
            jobs=[(Path(j["root"]),j["plan"]["planned_max_original_vitis_calls"]) for j in plan["jobs"]
                  if "--run-smoke" in argv or j["plan"]["split"]==phase]
    if sum(n for _,n in jobs)!=h:raise ValueError("Registered job budgets differ from original authorization")
    rows=[]
    for job,n in jobs:
        path=_inside(root,job)
        if not path.is_dir():raise ValueError("Missing original native job")
        files=sorted(path.rglob("vitis_invocation.json"))
        if len(files)!=n:raise ValueError("Original native invocation count differs: "+str(job))
        rows.extend(("vitis_hls",p) for p in files)
    return rows


def native_ledger(root,schedule,complete):
    root=Path(root).absolute()
    if set(complete)!={s["id"] for s in schedule["stages"]}:raise ValueError("Complete original campaign required")
    rows=[];seen=set();stages=[]
    for stage in schedule["stages"]:
        ident=stage["id"];receipt=complete[ident];paths=_paths(root,stage,receipt)
        local=[]
        for tool,path in paths:
            p=_inside(root,path)
            if p in seen:raise ValueError("Original native receipt assigned to multiple stages")
            seen.add(p)
            inv=_json(root,p);seconds=inv.get("duration_seconds")
            if (inv.get("tool")!=tool or type(seconds) not in (int,float) or not isfinite(seconds) or seconds<0
                    or type(inv.get("completed_successfully")) is not bool or type(inv.get("timed_out")) is not bool
                    or (inv.get("returncode") is not None and type(inv["returncode"]) is not int)):
                raise ValueError("Invalid original invocation accounting record")
            row={"stage":ident,"block":stage["block"],"tool":tool,"original_receipt_relative_path":str(p.relative_to(root)),
                 "receipt_sha256":file_sha(p),"recorded_vendor_seconds":seconds,"returncode":inv["returncode"],
                 "timed_out":inv["timed_out"],"process_completed_successfully":inv["completed_successfully"],
                 "process_success_not_design_qualification":True}
            rows.append(row);local.append(row)
        counts={tool:sum(r["tool"]==tool for r in local) for tool in ("vitis_hls","vivado")}
        if counts!={"vitis_hls":receipt["authorized_hls_calls"],"vivado":receipt["authorized_vivado_calls"]}:
            raise ValueError("Original native receipt totals differ from admitted calls")
        stages.append({"stage":ident,"block":stage["block"],"registered_hls_max":stage["max_hls_calls"],
                       "registered_vivado_max":stage["max_vivado_calls"],"receipt_backed_hls_calls":counts["vitis_hls"],
                       "receipt_backed_vivado_calls":counts["vivado"],
                       "recorded_vendor_seconds":fsum(r["recorded_vendor_seconds"] for r in local),
                       "failed_or_unsuccessful_processes":sum(not r["process_completed_successfully"] for r in local)})
    totals={tool:{"receipt_backed_calls":sum(r["tool"]==tool for r in rows),
                 "recorded_vendor_seconds":fsum(r["recorded_vendor_seconds"] for r in rows if r["tool"]==tool)}
            for tool in ("vitis_hls","vivado")}
    return rows,stages,{"schema":"fpgai-research/rl-paper-native-ledger/v1","by_tool":totals,
                        "native_calls_by_accounting":0,"receipt_inventory_not_independent_scientific_audit":True,
                        "duration_is_recorded_vendor_time_not_end_to_end_wall_time":True}
