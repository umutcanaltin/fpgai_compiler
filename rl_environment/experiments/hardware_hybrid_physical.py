"""Prospective physical follow-up of audited hybrid-search designs.

No extra HLS calls. Full evaluation requires an audited separate physical
smoke. Native invocation is explicit and bounded; original cases immutable.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from . import hardware_warm_start as warm
from .hardware_experiment import _compatible_smoke_plan
from .hardware_followup import (_sha,_digest,_stage_physical,_verify_inputs,_physical_result,
    _launch_prepared,SOURCE_FILES)
from .hardware_campaign import _regular_file,_write_json_new
from ..evaluation.hardware_hybrid_physical import selected_trial,periods
from ..evaluation.hardware_followup_selection import summarize_routed_clock_sweep
from fpgai_research.toolchains.vivado.project import make_vivado_tcl
from fpgai_research.toolchains.vivado.rtl_inputs import inventory_vitis_rtl
from fpgai_research.experiments.results import _attested,_native_tool_identity

SCHEMA="fpgai-research/rl-hybrid-physical/v1"


def _disjoint(*paths):
    resolved=[Path(p).expanduser().absolute() for p in paths if p is not None]
    for i,a in enumerate(resolved):
        if a.is_symlink():raise ValueError("Unsafe physical study root")
        for b in resolved[:i]:
            if a.resolve().is_relative_to(b.resolve()) or b.resolve().is_relative_to(a.resolve()):
                raise ValueError("Original native, warm and physical evidence roots must be disjoint")


def _selections(saved,warm_root,smoke_warm_root):
    root,tasks,reg=warm._registration(saved,warm_root)
    physical=saved["registered_hybrid_physical"]
    if not physical["enabled"]:raise ValueError("Hybrid physical follow-up not registered")
    smoke=warm._warm_smoke(saved,tasks,root,smoke_warm_root)
    acceptance=warm._acceptance(saved,tasks)
    sources=warm._sources(saved,tasks,acceptance)
    checkpoints,surrogates=warm._macro_checkpoints(saved,tasks,reg,root,acceptance,sources,
        supervised_seeds=saved["options"]["seeds"])
    runs={}
    # All registered arms and seeds must independently audit before choosing.
    for job in reg["jobs"]:
        runs[job["id"]]=warm._job(saved,root,tasks,reg,job,acceptance,sources[job["seed"]],run=False,
            macro_checkpoint=warm._checkpoint_for(checkpoints,job),
            surrogate=surrogates.get(job["seed"]) if job["arm"]=="surrogate_init_search" else None)
    index={t.id:t for t in tasks};rows=[];seed=physical["seed"]
    for task_id in physical["task_ids"]:
        task=index[task_id]
        for method in physical["arms"]:
            label,arm=method["method"],method["arm"]
            job_id=f"s{seed}_{arm}"
            job=next(j for j in reg["jobs"] if j["id"]==job_id)
            total=job["calls_per_task"];budget=total if method["extended"] else physical["equal_budget"]
            selected=selected_trial(runs[job_id][task_id],budget=budget,total=total)
            base={"id":f"{task_id}__{label}","task_id":task_id,"method":label,"job":job_id,"part":task.part,
                  "selection_budget":budget,"selected_original_case":None,"prepared":False}
            if selected is None:
                rows.append({**base,"status":"NO_QUALIFIED_HLS_CASE_NO_REPLACEMENT"});continue
            src=Path(selected["native_case"])
            row={**base,"selected_original_case":str(src),"original_state_sha256":selected["state_sha256"],
                "original_qualified_hls_latency_ns":selected["qualified_latency_ns"],
                "original_hls_requested_clock_ns":selected["requested_clock_ns"],"step":selected["step"],
                "original_hls_cycles":selected["native_audit"]["hls_worst_case_cycles"]}
            try:
                inv=_attested(src/"vitis_invocation.json","vitis_hls",src/"run_hls.tcl",src/"model.cpp",src/"tb.cpp")
                inventory=inventory_vitis_rtl(src)
                if (not _native_tool_identity(inv,"vitis_hls") or not inventory["rtl_sha256"]
                    or inv["rtl_output_sha256"]!=inventory["rtl_sha256"] or inv["rom_output_sha256"]!=inventory["rom_sha256"]):
                    raise ValueError("Original HLS RTL/ROM differs from invocation")
                ready={"prepared":True,"status":"SOURCE_READY_NOT_ROUTED","rtl_inventory":inventory,
                    "source_sha256":{n:_sha(src/n) for n in SOURCE_FILES},"original_invocation_sha256":_sha(src/"vitis_invocation.json")}
            except (OSError,ValueError,TypeError,KeyError) as error:
                ready={"prepared":False,"status":"ORIGINAL_RTL_UNAVAILABLE_NO_REPLACEMENT","reason":str(error)}
            for period in periods(selected["requested_clock_ns"]):
                case={**row,**ready,"id":f"{row['id']}__p{round(period*100):04d}","clock_ns":period}
                if case["prepared"]:
                    case["vivado_tcl_sha256"]=sha256(make_vivado_tcl(part=task.part,clock_ns=period,strict_internal_timing=True).encode()).hexdigest()
                rows.append(case)
    if len(rows)>physical["max_vivado_calls"]:raise ValueError("Physical selection exceeded prospective budget")
    return {"schema":SCHEMA,"plan_sha256":_digest(saved),"warm_root":str(root),
        "warm_smoke":smoke,"registration":physical,"physical_cases":rows,"native_calls_by_prepare":0}


def prepare(saved,warm_root,root,*,smoke_warm_root=None):
    root=Path(root).expanduser().absolute()
    _disjoint(saved["root"],warm_root,root,smoke_warm_root)
    if root.exists():raise FileExistsError("Physical follow-up must be fresh")
    doc=_selections(saved,warm_root,smoke_warm_root)
    root.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=root.parent,prefix=".hybrid-physical-") as tmp:
        stage=Path(tmp)/"followup";stage.mkdir()
        for row in doc["physical_cases"]:_stage_physical(stage,row)
        _write_json_new(stage/"followup.json",doc)
        if root.exists() or root.is_symlink():raise FileExistsError("Original physical root appeared")
        stage.rename(root)
    return doc


def _load(saved,warm_root,root,smoke_warm_root):
    root=Path(root).expanduser().absolute()
    _disjoint(saved["root"],warm_root,root,smoke_warm_root)
    doc=json.loads(_regular_file(root/"followup.json").read_text())
    if doc!=_selections(saved,warm_root,smoke_warm_root):raise ValueError("Original hybrid physical selection changed")
    return root,doc


def _observations(root,doc):
    rows=[]
    for row in doc["physical_cases"]:
        if not row["prepared"]:
            rows.append({"id":row["id"],"status":row["status"],"strict_clean_DRC_E4":False});continue
        try:
            obs=_physical_result(root/"physical"/row["id"],row)
            # HLS schedule cycles at a physically qualified period is only
            # a derived estimate, never RTL/board-measured inference latency.
            obs["hls_cycles_times_routed_period_ns"]=row["original_hls_cycles"]*row["clock_ns"] if obs["strict_clean_DRC_E4"] else None
            if (root/"physical"/row["id"]/"vivado"/"vivado_invocation.json").is_file() and obs["status"] in ("STRICT_CLEAN_DRC_OOC_E4","ROUTED_OBSERVATION_NOT_STRICT_E4"):
                inv=json.loads(_regular_file(root/"physical"/row["id"]/"vivado"/"vivado_invocation.json").read_text())
                obs["vivado_identity"]={"executable":inv["executable"],"version":inv["tool_version_output"]}
            rows.append(obs)
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            rows.append({"id":row["id"],"status":"NOT_AUDITED","reason":str(exc),"strict_clean_DRC_E4":False})
    return rows


def _physical_smoke(saved,root,smoke_warm_root,smoke_physical_root,*,measurements=None):
    if saved["options"]["profile"]=="smoke":
        if smoke_physical_root is not None:raise ValueError("Physical smoke cannot depend on itself")
        return None
    if smoke_warm_root is None or smoke_physical_root is None:raise ValueError("Full physical launch requires independent physical smoke")
    tasks=warm._rebuild(saved);smoke=_compatible_smoke_plan(saved,tasks)
    _disjoint(root,smoke_physical_root,smoke_warm_root,smoke["root"])
    sr,doc=_load(smoke,smoke_warm_root,smoke_physical_root,None)
    observations=_observations(sr,doc)
    ready={r["id"] for r in doc["physical_cases"] if r["prepared"]}
    audited=[o for o in observations if o["id"] in ready]
    if (not ready or any(o["status"] not in ("STRICT_CLEAN_DRC_OOC_E4","ROUTED_OBSERVATION_NOT_STRICT_E4") for o in audited)
        or not any(o["strict_clean_DRC_E4"] for o in audited)):
        raise ValueError("Physical smoke must complete all prepared cases and qualify at least one internal route")
    identities={json.dumps(o["vivado_identity"],sort_keys=True) for o in audited}
    if len(identities)!=1:raise ValueError("Mixed physical smoke tool identities")
    if measurements is not None:
        from .hardware_experiment import _case_bytes
        for ident in sorted(ready):
            case=sr/"physical"/ident
            receipt=json.loads(_regular_file(case/"vivado"/"vivado_invocation.json").read_text())
            measurements.append((_case_bytes(case),receipt.get("duration_seconds")))
    return json.loads(next(iter(identities)))


def _identity(vivado):
    import os,shutil,subprocess
    executable=shutil.which(vivado)
    if executable is None:raise ValueError("Vivado executable unavailable")
    path=str(Path(executable).resolve())
    env=os.environ.copy();env["LC_ALL"]="C"
    probe=subprocess.run([path,"-version"],text=True,capture_output=True,timeout=30,check=False,env=env)
    if probe.returncode!=0:raise ValueError("Vivado version probe failed")
    return {"executable":path,"version":(probe.stdout or probe.stderr)[:4096]}


def run_cases(saved,warm_root,root,*,ids,authorize,smoke_warm_root=None,smoke_physical_root=None,vivado="vivado",timeout=14400):
    root,doc=_load(saved,warm_root,root,smoke_warm_root)
    if type(authorize) is not int or authorize<1 or authorize!=len(ids) or len(set(ids))!=len(ids):
        raise ValueError("Exact distinct physical case authorization required")
    lookup={r["id"]:r for r in doc["physical_cases"] if r["prepared"]}
    if not set(ids)<=set(lookup):raise ValueError("Unknown or unavailable physical case")
    # Refuse entire requested batch if any original case is already attempted.
    for ident in ids:
        dest=root/"physical"/ident;_verify_inputs(dest,lookup[ident]);vd=dest/"vivado"
        if any((vd/n).exists() or (vd/n).is_symlink() for n in ("vivado_invocation.json","logs","reports",".launch.lock")):
            raise FileExistsError("Physical case already attempted; no retry")
    measurements=[]
    accepted=_physical_smoke(saved,root,smoke_warm_root,smoke_physical_root,measurements=measurements)
    if accepted is not None:
        if _identity(vivado)!=accepted:raise ValueError("Vivado identity differs from physical smoke")
        import shutil
        from ..evaluation.hardware_capacity import cohort_projection
        floor=cohort_projection({"physical":measurements},{"physical":len(ids)},free_bytes=shutil.disk_usage(root).free,tool="vivado")
        if not floor["combined_floor_fits_current_free_storage"]:raise ValueError("Insufficient free disk for authorized Vivado batch")
    result=[]
    for ident in ids:
        result.append(_launch_prepared(root,lookup[ident],vivado=vivado,timeout=timeout))
    return {"schema":SCHEMA,"completed_cases":result,"authorized_vivado_calls":authorize}


def audit(saved,warm_root,root,*,smoke_warm_root=None,smoke_physical_root=None):
    root,doc=_load(saved,warm_root,root,smoke_warm_root)
    accepted=_physical_smoke(saved,root,smoke_warm_root,smoke_physical_root)
    rows=_observations(root,doc)
    if accepted is not None and any(r.get("vivado_identity")!=accepted for r in rows if "vivado_identity" in r):
        raise ValueError("Full physical observation differs from smoke Vivado identity")
    return {"schema":SCHEMA,"native_calls_by_audit":0,"physical":rows,
        "routed_clock_sweep":summarize_routed_clock_sweep(doc["physical_cases"],rows),
        "strict_count":sum(r["strict_clean_DRC_E4"] for r in rows),"board_deployment_qualified":False,
        "latency_measured_on_board":False}


def capacity(saved,warm_root,root,*,smoke_warm_root,smoke_physical_root):
    """Projection can precede full HLS training; use registered maximum."""
    import shutil
    from ..evaluation.hardware_capacity import cohort_projection
    root=Path(root).expanduser().absolute()
    _disjoint(saved["root"],warm_root,root,smoke_warm_root,smoke_physical_root)
    warm._rebuild(saved)
    reg=saved["registered_hybrid_physical"]
    if saved["options"]["profile"]!="full" or not reg["enabled"]:raise ValueError("Physical capacity requires registered full hybrid study")
    measurements=[]
    accepted=_physical_smoke(saved,root,smoke_warm_root,smoke_physical_root,measurements=measurements)
    location=root
    while not location.exists():location=location.parent
    projection=cohort_projection({"physical":measurements},{"physical":reg["max_vivado_calls"]},
                                 free_bytes=shutil.disk_usage(location).free,tool="vivado")
    return {"schema":SCHEMA,"status":"AUDITED_PHYSICAL_SMOKE_CAPACITY_ESTIMATE","tool_identity":accepted,
            "full_registered_maximum":reg["max_vivado_calls"],"projection":projection,
            "projects_full_upper_bound_not_remaining_attempts":True,"native_launches_authorized":False}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan-file",required=True);p.add_argument("--warm-root",required=True);p.add_argument("--root",required=True)
    p.add_argument("--smoke-warm-root");p.add_argument("--smoke-physical-root");p.add_argument("--vivado",default="vivado");p.add_argument("--timeout",type=int,default=14400)
    modes=p.add_mutually_exclusive_group(required=True);modes.add_argument("--prepare",action="store_true");modes.add_argument("--audit",action="store_true");modes.add_argument("--capacity",action="store_true");modes.add_argument("--run-case",action="append")
    p.add_argument("--authorize-calls",type=int);a=p.parse_args(argv)
    try:
        saved=json.loads(_regular_file(Path(a.plan_file)).read_text())
        common={"smoke_warm_root":a.smoke_warm_root}
        if a.prepare or a.audit or a.capacity:
            if a.authorize_calls is not None:raise ValueError("Prepare/audit/capacity authorizes zero native calls")
            if a.prepare:result=prepare(saved,a.warm_root,a.root,**common)
            elif a.capacity:result=capacity(saved,a.warm_root,a.root,smoke_physical_root=a.smoke_physical_root,**common)
            else:result=audit(saved,a.warm_root,a.root,smoke_physical_root=a.smoke_physical_root,**common)
        else:result=run_cases(saved,a.warm_root,a.root,ids=a.run_case,authorize=a.authorize_calls,
                            smoke_physical_root=a.smoke_physical_root,vivado=a.vivado,timeout=a.timeout,**common)
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as e:
        print(f"Hybrid physical follow-up stopped: {e}",file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
