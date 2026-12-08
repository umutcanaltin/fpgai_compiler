"""Read original smoke case sizes and durations after journaled native audits."""
import json
import os
from pathlib import Path


def _json(path):
    if path.is_symlink() or not path.is_file():raise ValueError("Unsafe original smoke receipt")
    return json.loads(path.read_text())


def _case_bytes(root):
    total=0
    for directory,dirs,files in os.walk(root,followlinks=False):
        for name in dirs+files:
            if (Path(directory)/name).is_symlink():raise ValueError("Symlink in original smoke evidence")
        for name in files:
            p=Path(directory)/name
            if not p.is_file():raise ValueError("Nonregular original smoke artifact")
            total+=p.stat().st_size
    return total


def _arg(stage,flag):
    args=stage.get("argv") or []
    return args[args.index(flag)+1] if flag in args else None


def _inside(root,path):
    path=Path(path).absolute()
    if not path.resolve().is_relative_to(root.resolve()) or path.resolve()!=path:
        raise ValueError("Smoke evidence must be inside original nonsymlink paper root")
    if os.stat(path).st_dev!=os.stat(root).st_dev:
        raise ValueError("Combined capacity requires a single paper evidence volume")
    return path


def smoke_measurements(root,schedule,completed):
    root=Path(root).absolute();groups={}
    for s in schedule["stages"]:
        if s["block"]!="smoke" or s["id"] not in completed:continue
        ident=s["id"];parts=ident.split(".");h=s["max_hls_calls"];v=s["max_vivado_calls"]
        if not (h or v):continue
        expected=h
        if v:
            base=_inside(root,_arg(s,"--root"))
            doc=_json(base/"followup.json")
            prepared=[r["id"] for r in doc["physical_cases"] if r["prepared"]]
            expected=len(prepared)
            if not 0<expected<=v:raise ValueError("Invalid original routed smoke cohort")
            cases=[_inside(root,base/"physical"/i) for i in prepared]
            receipts=[p/"vivado"/"vivado_invocation.json" for p in cases]
        else:
            plan=_json(_inside(root,_arg(s,"--plan-file")))
            if "warm" in parts or "family" in parts:
                base=_inside(root,_arg(s,"--root"))
                if "warm" in parts:
                    reg=plan["registered_warm_start"]
                    jobs=reg["macro_training_jobs"] if parts[-1]=="train" else reg["jobs"]
                else:
                    reg=plan["registered_family_transfer"]
                    jobs=reg["training_jobs"] if parts[-1]=="train" else reg["evaluation_jobs"]
                job_roots=[_inside(root,base/j["id"]) for j in jobs]
                receipts=[p for job in job_roots for p in sorted(job.rglob("vitis_invocation.json"))]
            else:
                job_roots=[_inside(root,j["root"]) for j in plan["jobs"]]
                receipts=[p for job in job_roots for p in sorted(job.rglob("vitis_invocation.json"))]
            cases=[_inside(root,p.parent) for p in receipts]
        if len(receipts)!=expected or len(set(cases))!=expected:raise ValueError("Original smoke invocation inventory differs from registered calls: "+ident)
        groups[ident]=[(_case_bytes(case),_json(_inside(root,receipt))["duration_seconds"]) for case,receipt in zip(cases,receipts)]
    return groups
