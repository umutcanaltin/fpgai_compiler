"""Balanced family-only macro policy transfer using original audited HLS.

Run locally in explicit foreground phases; reuse the main warm cold prefix
only in the report, never as a training label. No family checkpoint receives
weights from the original mixed-family PPO, even though its hyperparameters
and the tool qualification are shared.
"""
import argparse
import json
from pathlib import Path
import sys
from . import hardware_warm_start as warm
from . import hardware_macro_training as macro
from .hardware_experiment import _compatible_smoke_plan,_check_full_launch
from .hardware_campaign import _write_json_new
from .hardware_warm_recovery import exclusive_job
from ..evaluation.hardware_warm_phase import phase_schedule
from ..evaluation.hardware_statistics import paired_budget_rows,summarize_budget

SCHEMA="fpgai-research/rl-family-transfer/v1"


def _disjoint(*paths):
    resolved=[Path(p).expanduser().absolute() for p in paths if p is not None]
    for i,a in enumerate(resolved):
        if a.is_symlink():raise ValueError("Unsafe family-transfer root")
        for b in resolved[:i]:
            if a.resolve().is_relative_to(b.resolve()) or b.resolve().is_relative_to(a.resolve()):
                raise ValueError("Family-transfer and original evidence roots must be disjoint")


def _registration(saved,root):
    root,tasks,_=warm._registration(saved,root)
    reg=saved["registered_family_transfer"]
    if not reg["enabled"]:raise ValueError("Family transfer not registered")
    return root,tasks,reg


def _context(saved,root):
    root,tasks,reg=_registration(saved,root)
    acceptance=warm._acceptance(saved,tasks)
    # Plans only, not incremental trained weights. Original native smoke
    # qualifies tools, but supplies no labels or weights to family policies.
    split=reg["split"]
    sources={seed:next(j for j in saved["jobs"] if j["id"]==f"s{seed}_ppo_{split}") for seed in saved["options"]["seeds"]}
    return root,tasks,reg,acceptance,sources


def _checkpoints(saved,root,tasks,reg,acceptance,sources,*,diagnostics=None):
    checkpoints={}
    for j in reg["training_jobs"]:
        rows=[] if diagnostics is not None else None
        checkpoints[j["id"]]=macro.audit(saved,tasks,j,sources[j["seed"]],root,acceptance,diagnostics=rows)["checkpoint"]
        if diagnostics is not None:diagnostics.extend(rows)
    return checkpoints


def _evaluate(saved,root,tasks,reg,acceptance,sources,checkpoints,job,**kw):
    return warm._job(saved,root,tasks,reg,job,acceptance,sources[job["seed"]],
                     macro_checkpoint=checkpoints[job["training_job_id"]],**kw)


def _smoke(saved,root,tasks,smoke_root):
    if saved["options"]["profile"]=="smoke":
        if smoke_root is not None:raise ValueError("Family smoke cannot depend on itself")
        return None
    if smoke_root is None:raise ValueError("Full family study requires separate audited family smoke")
    smoke=_compatible_smoke_plan(saved,tasks)
    _disjoint(root,smoke_root,saved["root"],smoke["root"])
    sr,st,reg,acceptance,sources=_context(smoke,smoke_root)
    if reg["families"]!=saved["registered_family_transfer"]["families"]:
        raise ValueError("Family smoke and full source families differ")
    checkpoints=_checkpoints(smoke,sr,st,reg,acceptance,sources)
    total=reg["training_native_calls"]
    for job in reg["evaluation_jobs"]:
        rows=_evaluate(smoke,sr,st,reg,acceptance,sources,checkpoints,job,run=False)
        total+=sum(map(len,rows.values()))
    if total!=reg["max_native_calls"]:raise ValueError("Family smoke inventory differs")
    return {"status":"AUDITED_FAMILY_SMOKE_COMPLETE","native_calls":total,"native_calls_by_audit":0,
            "performance_threshold_not_used":True}


def status(saved,root):
    root,_,reg=_registration(saved,root)
    phases={}
    for name,key in (("train","training_jobs"),("evaluate","evaluation_jobs")):
        rows=[warm._status_row(root,j,training=name=="train") for j in reg[key]]
        blockers=[r["id"] for r in rows if r["status"] not in ("FRESH","COMPLETE_INVENTORY_REQUIRES_AUDIT")]
        phases[name]={"jobs":rows,"fresh_calls":None if blockers else sum(r["native_calls"] for r in rows if r["status"]=="FRESH"),
                      "partial_blockers":blockers,"registered_calls":sum(r["native_calls"] for r in rows)}
    return {"schema":SCHEMA,"registration":reg,"phases":phases,"inventory_is_not_independent_audit":True,"native_calls_by_status":0}


def run_phase(saved,root,phase,authorize,*,smoke_root=None):
    if phase not in ("train","evaluate"):raise ValueError("Unknown family phase")
    root,tasks,reg,acceptance,sources=_context(saved,root)
    _smoke(saved,root,tasks,smoke_root)
    training=phase=="train";jobs=reg["training_jobs"] if training else reg["evaluation_jobs"]
    complete,fresh,total=phase_schedule([warm._status_row(root,j,training=training) for j in jobs],authorize=authorize)
    checkpoints={} if training else _checkpoints(saved,root,tasks,reg,acceptance,sources)
    def audit(job):
        if training:return macro.audit(saved,tasks,job,sources[job["seed"]],root,acceptance)
        return _evaluate(saved,root,tasks,reg,acceptance,sources,checkpoints,job,run=False)
    by_id={j["id"]:j for j in jobs}
    for item in complete:
        with exclusive_job(root,item["id"]):audit(by_id[item["id"]])
    if total:_check_full_launch(acceptance,vitis=saved["options"]["vitis"],root=root,calls=total)
    for item in fresh:
        j=by_id[item["id"]]
        with exclusive_job(root,j["id"]):
            if (root/j["id"]).exists() or (root/j["id"]).is_symlink():raise FileExistsError("Family job appeared after admission")
            if training:macro.train(saved,tasks,j,sources[j["seed"]],root,acceptance,j["native_calls"])
            else:
                rows=_evaluate(saved,root,tasks,reg,acceptance,sources,checkpoints,j,run=True,authorize=j["native_calls"])
                if rows!=audit(j):raise ValueError("Family evaluation replay differs")
    return {"schema":SCHEMA,"status":"AUDITED_PHASE_COMPLETE","phase":phase,"authorized_new_native_calls":total,
            "reused_complete_jobs":len(complete),"completed_jobs":len(jobs)}


def run_job(saved,root,ident,authorize,*,smoke_root=None,resume=False,segment=None):
    root,tasks,reg,acceptance,sources=_context(saved,root)
    _smoke(saved,root,tasks,smoke_root)
    train=next((j for j in reg["training_jobs"] if j["id"]==ident),None)
    evaluate=next((j for j in reg["evaluation_jobs"] if j["id"]==ident),None)
    if train is None and evaluate is None:raise ValueError("Unknown registered family job")
    with exclusive_job(root,ident):
        if train is not None:
            return macro.train(saved,tasks,train,sources[train["seed"]],root,acceptance,authorize,resume=resume,segment=segment)
        checkpoints=_checkpoints(saved,root,tasks,reg,acceptance,sources)
        rows=_evaluate(saved,root,tasks,reg,acceptance,sources,checkpoints,evaluate,run=True,authorize=authorize,resume=resume,segment=segment)
        count=sum(map(len,rows.values()))
        if count==evaluate["native_calls"] and rows!=_evaluate(saved,root,tasks,reg,acceptance,sources,checkpoints,evaluate,run=False):
            raise ValueError("Family evaluation replay differs")
        return {"schema":SCHEMA,"status":"AUDITED_COMPLETE" if count==evaluate["native_calls"] else "PAUSED_AT_COMPLETED_TASK_BOUNDARY",
                "job":ident,"original_native_calls":count,"remaining_native_calls":evaluate["native_calls"]-count}


def report(saved,root,warm_root,output,*,smoke_root=None):
    root,tasks,reg,acceptance,sources=_context(saved,root)
    _smoke(saved,root,tasks,smoke_root)
    _disjoint(root,warm_root,output,saved["root"],smoke_root)
    wr,_,wreg=warm._registration(saved,warm_root)
    diagnostics=[]
    checkpoints=_checkpoints(saved,root,tasks,reg,acceptance,sources,diagnostics=diagnostics)
    from ..evaluation.hardware_macro_diagnostics import summarize_macro_training
    training_curves=summarize_macro_training(reg["training_jobs"],diagnostics)
    results={}
    for job in reg["evaluation_jobs"]:
        results[job["seed"],job["source_family"]]=_evaluate(saved,root,tasks,reg,acceptance,sources,checkpoints,job,run=False)
    calls=wreg["calls_per_task"];curves=[];summaries=[]
    for seed in saved["options"]["seeds"]:
        cold=next(j for j in wreg["jobs"] if j["seed"]==seed and j["arm"]=="cold_search")
        # No model checkpoint needed by the cold arm.
        baseline=warm._job(saved,wr,tasks,wreg,cold,acceptance,sources[seed],run=False)
        for target,ids in reg["heldout_ids_by_family"].items():
            same=results[seed,target]
            for source in reg["families"]:
                transferred=results[seed,source]
                controls=[("cold_search",baseline),("same_family",same)] if source!=target else [("cold_search",baseline)]
                for label,a in controls:
                    rows=paired_budget_rows({k:a[k][:calls] for k in ids},{k:transferred[k][:calls] for k in ids},
                        seed=seed,split=reg["split"],baseline_label=label,candidate_label="same_family" if source==target else "different_family",calls=calls)
                    curves.extend({**r,"source_family":source,"target_family":target} for r in rows)
    for source,target,label in sorted({(r["source_family"],r["target_family"],r["baseline"]) for r in curves}):
        for budget in range(1,calls+1):
            values=[r for r in curves if (r["source_family"],r["target_family"],r["baseline"],r["budget"])==(source,target,label,budget)]
            stats=summarize_budget(values,expected_seeds=saved["options"]["seeds"],expected_tasks=reg["heldout_ids_by_family"][target],request_intervals=False)
            if stats is None:raise ValueError("Incomplete paired family cohort")
            summaries.append({"source_family":source,"target_family":target,"baseline":label,"budget":budget,**stats})
    output=Path(output).expanduser().absolute();output.mkdir(parents=True,exist_ok=False)
    warm._csv(output/"family_budget_curves.csv",curves);warm._csv(output/"family_summary.csv",summaries)
    warm._csv(output/"macro_training_diagnostics.csv",diagnostics);warm._csv(output/"macro_training_pass_curves.csv",training_curves)
    result={"schema":SCHEMA,"status":"AUDITED_COMPLETE","registration":reg,"summary":summaries,
            "original_family_native_calls":reg["max_native_calls"],"cold_prefix_reused_not_double_counted":True,
            "macro_training_diagnostic_rows":len(diagnostics),"macro_training_pass_curves":training_curves,
            "native_calls_by_report":0,"secondary_descriptive_not_primary_inference":True}
    _write_json_new(output/"summary.json",result);return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan-file",required=True);p.add_argument("--root",required=True)
    p.add_argument("--smoke-root");p.add_argument("--warm-root");p.add_argument("--authorize-calls",type=int)
    p.add_argument("--resume",action="store_true");p.add_argument("--stop-after",type=int,help="Complete episodes (train) or tasks (evaluate)")
    modes=p.add_mutually_exclusive_group(required=True);modes.add_argument("--status",action="store_true")
    modes.add_argument("--run-phase",choices=("train","evaluate"));modes.add_argument("--run-job");modes.add_argument("--report")
    a=p.parse_args(argv)
    try:
        saved=warm._json(a.plan_file)
        if (a.resume or a.stop_after is not None) and not a.run_job:raise ValueError("Resume/segment options require explicit job")
        if a.status or a.report:
            if a.authorize_calls is not None:raise ValueError("Status/report authorizes zero native calls")
            if a.report and not a.warm_root:raise ValueError("Report needs original warm cold reference root")
            result=status(saved,a.root) if a.status else report(saved,a.root,a.warm_root,a.report,smoke_root=a.smoke_root)
        elif a.run_phase:result=run_phase(saved,a.root,a.run_phase,a.authorize_calls,smoke_root=a.smoke_root)
        else:result=run_job(saved,a.root,a.run_job,a.authorize_calls,smoke_root=a.smoke_root,resume=a.resume,segment=a.stop_after)
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as e:
        print(f"Family transfer stopped: {e}",file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
