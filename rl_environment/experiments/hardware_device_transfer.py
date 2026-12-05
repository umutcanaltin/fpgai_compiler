"""Prospective zero-shot device transfer using frozen original source policies.

No new architecture oracle. The target uses the original compiler and Gym
with explicit target caps and the same numerical cohort. Separate target
smoke is mandatory; its distinct graphs are never used to update the
transferred policy. No target-device training or native calls by preparation.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from .hardware_campaign import (TASK_SCHEMA, _TASK_KEYS, read_tasks, campaign_plan,
                                run_campaign, source_preflight, _regular_file,
                                _write_json_new, _read_jsonl, _source_revision)
from .hardware_experiment import (build_plan, _rebuild, audit_job, _case_tool_identity,
                                  verify_smoke_acceptance, _check_full_launch, execute_job)
from .hardware_followup import _audited_full
from .hardware_report import _csv
from ..evaluation.hardware_statistics import paired_budget_rows, summarize_budget

SCHEMA = "fpgai-research/rl-device-transfer/v1"
METHODS = ("random", "untrained_gnn", "ppo")


def digest(path):
    return sha256(_regular_file(Path(path)).read_bytes()).hexdigest()


def validate_target(target, source_parts):
    if not isinstance(target, dict) or set(target) != {"part","resource_caps","max_parallel_units"}:
        raise ValueError("Explicit target part, five resource caps and parallelism limit required")
    if (not isinstance(target["part"],str) or not re.fullmatch(r"[A-Za-z0-9_.+\-]+",target["part"])
            or target["part"] in source_parts):
        raise ValueError("Target must be a distinct explicit FPGA part")
    caps=target["resource_caps"]
    if not isinstance(caps,list) or len(caps)!=5 or any(type(x) is not int or x<0 for x in caps):
        raise ValueError("Explicit nonnegative LUT/FF/DSP/BRAM18K/URAM caps required")
    if type(target["max_parallel_units"]) is not int or not 1<=target["max_parallel_units"]<=128:
        raise ValueError("Explicit target parallelism limit outside 1..128")
    return target


def retarget_records(tasks,target,*,test_only=False):
    validate_target(target,{t.part for t in tasks})
    result=[]
    for task in tasks:
        if test_only and task.split!="test":continue
        row={k:v for k,v in task.metadata().items() if k in _TASK_KEYS and v is not None}
        row.update(target)
        result.append(row)
    if not result:raise ValueError("Empty transfer cohort")
    return result


def _check_inputs(original,target,*,test_only=False):
    expected=[t for t in original if not test_only or t.split=="test"]
    if len(expected)!=len(target):raise ValueError("Transfer cohort count changed")
    for a,b in zip(expected,target):
        for field in ("id","split","onnx","samples","onnx_sha256","samples_sha256",
                      "max_absolute_error","initial_clock_ns","trained_mnist_directory",
                      "trained_mnist_kind","trained_mnist_asset_sha256"):
            if getattr(a,field)!=getattr(b,field):
                raise ValueError("Transfer changed original task identity: "+field)


def _plans(source,target_tasks,root,target):
    validate_target(target,{t["part"] for t in source["task_definitions"]})
    jobs=[]
    for job in source["jobs"]:
        p=job["plan"]
        if p["split"]!="test" or p["method"] not in METHODS:continue
        if not (p["message_passing"] and p["trial_history"] and p["contract_features"]):continue
        if job["id"]!=f"s{p['seed']}_{p['method']}_test":continue
        plan=campaign_plan(tasks=target_tasks,split="test",method=p["method"],
                           episodes=p["episodes"],calls_per_episode=p["original_vitis_calls_per_episode"],
                           total_authorized_calls=None,seed=p["seed"],evaluation=True,
                           checkpoint=p["checkpoint_loaded_for_frozen_evaluation"],hidden=p["hidden"],
                           ppo_epochs=p["ppo_epochs"] or 3,ppo_clip=p["ppo_clip"] or .2,
                           message_passing=True,use_trial_history=True,use_contract_features=True,
                           network_regime=p["network_regime"],clock_regime=p["clock_regime"],
                           reward_mode=p["reward_mode"],reward_reference_ns=p["reward_reference_ns"])
        if plan["schedule"]!=p["schedule"]:raise ValueError("Transfer episode order differs")
        jobs.append({"id":job["id"],"root":str(root/"native"/job["id"]),"plan":plan,
                     "stochastic_evaluation":job["stochastic_evaluation"]})
    if len(jobs)!=len(source["options"]["seeds"])*len(METHODS):
        raise ValueError("Incomplete source treatment cohort")
    return jobs


def prepare(source_plan,root,target):
    source_plan=Path(source_plan).expanduser().absolute()
    source=json.loads(_regular_file(source_plan).read_text())
    tasks=_rebuild(source)
    if source["options"]["profile"]!="full":raise ValueError("Transfer requires a full source plan")
    if source["options"]["clock_regime"] not in ("fixed","search"):raise ValueError("Unsupported transfer clock regime")
    validate_target(target,{t.part for t in tasks})
    root=Path(root).expanduser().absolute()
    if root.exists() or root.is_symlink() or root.is_relative_to(Path(source["root"])):
        raise ValueError("Transfer output must be fresh and outside source native study")
    if any(Path(j["root"]).exists() for j in source["jobs"]):
        raise ValueError("Transfer must be registered before any source full-study job")
    # Use the exact source smoke graphs, retargeted to explicit device caps.
    # This retains disjointness and tests target native infrastructure only.
    smoke_source_path=Path(source["options"]["smoke_plan_file"])
    if digest(smoke_source_path)!=source["smoke_plan_sha256"]:
        raise ValueError("Source smoke plan changed")
    smoke_source=json.loads(_regular_file(smoke_source_path).read_text())
    smoke_tasks=_rebuild(smoke_source)
    if any(Path(j["root"]).exists() for j in smoke_source["jobs"]):
        raise ValueError("Transfer must be registered before source smoke")
    root.mkdir(parents=True,exist_ok=False)
    target_manifest=root/"target_test_tasks.json"
    target_smoke_manifest=root/"target_smoke_tasks.json"
    _write_json_new(target_manifest,{"schema":TASK_SCHEMA,"tasks":retarget_records(tasks,target,test_only=True)})
    _write_json_new(target_smoke_manifest,{"schema":TASK_SCHEMA,"tasks":retarget_records(smoke_tasks,target)})
    target_tasks=read_tasks(target_manifest)
    target_smoke=read_tasks(target_smoke_manifest)
    _check_inputs(tasks,target_tasks,test_only=True)
    _check_inputs(smoke_tasks,target_smoke)
    smoke_opts=dict(smoke_source["options"])
    smoke_opts["smoke_plan_file"]=None
    smoke=build_plan(target_smoke,tasks_path=target_smoke_manifest,root=root/"target_smoke_native",
                     source_sha=source["source_revision_sha"],**smoke_opts)
    smoke_file=root/"target_smoke_plan.json"
    _write_json_new(smoke_file,smoke)
    jobs=_plans(source,target_tasks,root,target)
    for name,cohort,plans in (("target_smoke",target_smoke,[j["plan"] for j in smoke["jobs"]]),
                              ("target_test",target_tasks,[j["plan"] for j in jobs])):
        p=plans[0]
        receipt=source_preflight(cohort,clock_regime=p["clock_regime"],reward_mode=p["reward_mode"],
                                reward_reference_ns=p["reward_reference_ns"],
                                calls_per_episode=p["original_vitis_calls_per_episode"],policy_plans=plans)
        if receipt["native_vitis_calls"]!=0:raise RuntimeError("Unexpected native preflight")
        _write_json_new(root/f"{name}_preflight.json",receipt)
    result={"schema":SCHEMA,"source_revision_sha":source["source_revision_sha"],
            "source_plan":str(source_plan),"source_plan_sha256":digest(source_plan),
            "root":str(root),"target":target,"target_test_manifest_sha256":digest(target_manifest),
            "target_smoke_manifest_sha256":digest(target_smoke_manifest),
            "target_smoke_plan_sha256":digest(smoke_file),
            "target_test_preflight_sha256":digest(root/"target_test_preflight.json"),
            "target_smoke_preflight_sha256":digest(root/"target_smoke_preflight.json"),
            "jobs":jobs,"target_smoke_calls":smoke["total_native_call_budget"],
            "target_evaluation_calls":sum(j["plan"]["planned_max_original_vitis_calls"] for j in jobs),
            "source_checkpoint_only":True,"target_policy_updates":0,"native_calls_by_prepare":0,
            "device_identity_feature_present":False,
            "scope":"same_Vitis_backend_new_FPGA_part_and_resource_contract_not_cross_vendor"}
    _write_json_new(root/"transfer.json",result)
    return result


def load(root):
    root=Path(root).expanduser().absolute()
    saved=json.loads(_regular_file(root/"transfer.json").read_text())
    if saved.get("schema")!=SCHEMA or saved["root"]!=str(root) or saved["source_revision_sha"]!=_source_revision():
        raise ValueError("Transfer source or root changed")
    if digest(saved["source_plan"])!=saved["source_plan_sha256"]:raise ValueError("Original source plan changed")
    source=json.loads(_regular_file(Path(saved["source_plan"])).read_text())
    original=_rebuild(source)
    for file,key in (("target_test_tasks.json","target_test_manifest_sha256"),
                     ("target_smoke_tasks.json","target_smoke_manifest_sha256"),
                     ("target_smoke_plan.json","target_smoke_plan_sha256"),
                     ("target_test_preflight.json","target_test_preflight_sha256"),
                     ("target_smoke_preflight.json","target_smoke_preflight_sha256")):
        if digest(root/file)!=saved[key]:raise ValueError("Pinned transfer input changed: "+file)
    tasks=read_tasks(root/"target_test_tasks.json")
    _check_inputs(original,tasks,test_only=True)
    target=saved["target"]
    for task in tasks:
        if (task.part, list(task.resource_caps),task.max_parallel_units)!=(target["part"],target["resource_caps"],target["max_parallel_units"]):
            raise ValueError("Target hardware contract changed")
    smoke=json.loads(_regular_file(root/"target_smoke_plan.json").read_text())
    smoke_tasks=_rebuild(smoke)
    original_smoke=json.loads(_regular_file(Path(source["options"]["smoke_plan_file"])).read_text())
    _check_inputs(_rebuild(original_smoke),smoke_tasks)
    for t in smoke_tasks:
        if (t.part,list(t.resource_caps),t.max_parallel_units)!=(target["part"],target["resource_caps"],target["max_parallel_units"]):
            raise ValueError("Target smoke hardware contract changed")
    if saved["jobs"]!=_plans(source,tasks,root,target):raise ValueError("Transfer job registration changed")
    return saved,source,tasks,smoke


def run_job(root,ident,authorize):
    saved,source,tasks,smoke=load(root)
    job=next((j for j in saved["jobs"] if j["id"]==ident),None)
    if job is None:raise ValueError("Unknown frozen transfer job")
    plan=job["plan"]
    if type(authorize) is not int or authorize!=plan["planned_max_original_vitis_calls"]:
        raise ValueError("Exact original transfer evaluation budget required")
    if Path(job["root"]).exists() or Path(job["root"]).is_symlink():raise FileExistsError("Transfer job already attempted")
    # All source jobs and the source checkpoint lineage must audit first.
    _,source_acceptance,_=_audited_full(source)
    acceptance=verify_smoke_acceptance(smoke)
    if acceptance["tool_identity"]!=source_acceptance["tool_identity"]:
        raise ValueError("Source and target vendor identity differs")
    opts=source["options"]
    _check_full_launch(acceptance,vitis=opts["vitis"],root=job["root"],calls=authorize)
    result=run_campaign(tasks=tasks,plan=plan,output_root=job["root"],authorized_calls=authorize,
                        checkpoint=plan["checkpoint_loaded_for_frozen_evaluation"],
                        vitis=opts["vitis"],timeout=opts["timeout"],stochastic_evaluation=job["stochastic_evaluation"])
    audit=audit_job(job,tasks)
    if _case_tool_identity(_read_jsonl(Path(job["root"])/"trials.jsonl"))!=acceptance["tool_identity"]:
        raise ValueError("Transfer vendor identity changed")
    return {"job":ident,"result":result,"audit":audit}


def report(root,output):
    saved,source,tasks,smoke=load(root)
    _,a,original_trials=_audited_full(source)
    b=verify_smoke_acceptance(smoke)
    if a["tool_identity"]!=b["tool_identity"]:raise ValueError("Source/target tool identity differs")
    trials={}
    for job in saved["jobs"]:
        audit_job(job,tasks)
        rows=_read_jsonl(Path(job["root"])/"trials.jsonl")
        if _case_tool_identity(rows)!=b["tool_identity"]:raise ValueError("Transfer tool identity changed")
        trials[job["id"]]=rows
    seeds=source["options"]["seeds"]
    ids=source["registered_analysis"]["primary_test_task_ids"]
    paired=[]
    for seed in seeds:
        for control in ("random","untrained_gnn"):
            ca=trials[f"s{seed}_{control}_test"]
            po=trials[f"s{seed}_ppo_test"]
            calls=next(j["plan"]["original_vitis_calls_per_episode"] for j in saved["jobs"] if j["id"]==f"s{seed}_ppo_test")
            paired.extend(paired_budget_rows({t:[r for r in ca if r["task_id"]==t] for t in ids},
                        {t:[r for r in po if r["task_id"]==t] for t in ids},
                        seed=seed,split="test",baseline_label=control,candidate_label="ppo",calls=calls))
    summaries=[]
    for control in ("random","untrained_gnn"):
        for budget in range(1,calls+1):
            rows=[r for r in paired if r["baseline"]==control and r["budget"]==budget]
            stats=summarize_budget(rows,expected_seeds=seeds,expected_tasks=ids,request_intervals=False)
            if stats is None:raise ValueError("Incomplete transfer cohort")
            summaries.append({"baseline":control,"candidate":"ppo","budget":budget,**stats})
    # Matched source/target best-so-far curves use identical network/seed
    # cells. Different device caps can change feasibility; a conditional
    # ratio is not a same-device speedup or a cross-vendor result.
    device_rows=[]
    device_summaries=[]
    source_control_summaries=[]
    for seed in seeds:
        for method in METHODS:
            key=f"s{seed}_{method}_test"
            aa={t:[r for r in original_trials[key] if r["task_id"]==t] for t in ids}
            bb={t:[r for r in trials[key] if r["task_id"]==t] for t in ids}
            device_rows.extend({"method":method,**row} for row in paired_budget_rows(
                aa,bb,seed=seed,split="test",baseline_label="source_device",candidate_label="target_device",calls=calls))
        for control in ("random","untrained_gnn"):
            ca=original_trials[f"s{seed}_{control}_test"]
            po=original_trials[f"s{seed}_ppo_test"]
            source_control_summaries.extend(paired_budget_rows(
                {t:[r for r in ca if r["task_id"]==t] for t in ids},
                {t:[r for r in po if r["task_id"]==t] for t in ids},seed=seed,split="test",
                baseline_label=control,candidate_label="ppo",calls=calls))
    advantage=[]
    for budget in range(1,calls+1):
        for method in METHODS:
            rows=[r for r in device_rows if r["method"]==method and r["budget"]==budget]
            stats=summarize_budget(rows,expected_seeds=seeds,expected_tasks=ids,request_intervals=False)
            if stats is None:raise ValueError("Incomplete source/target matched device cohort")
            device_summaries.append({"method":method,"budget":budget,**stats})
        for control in ("random","untrained_gnn"):
            prior=summarize_budget([r for r in source_control_summaries if r["baseline"]==control and r["budget"]==budget],
                                    expected_seeds=seeds,expected_tasks=ids,request_intervals=False)
            if prior is None:raise ValueError("Incomplete source control cohort")
            target=next(r for r in summaries if r["baseline"]==control and r["budget"]==budget)
            advantage.append({"control":control,"candidate":"ppo","budget":budget,
                "source_win_score":prior["candidate_win_score"],"target_win_score":target["candidate_win_score"],
                "target_minus_source_win_score":target["candidate_win_score"]-prior["candidate_win_score"],
                "descriptive_not_causal_or_independent":True})
    output=Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():raise FileExistsError("Transfer report create-only")
    output.mkdir(parents=True,exist_ok=False)
    _csv(output/"paired_transfer_trials.csv",paired)
    _csv(output/"transfer_summary.csv",summaries)
    _csv(output/"paired_source_target_trials.csv",device_rows)
    _csv(output/"source_target_summary.csv",device_summaries)
    _csv(output/"learning_advantage_retention.csv",advantage)
    result={"schema":SCHEMA,"transfer_plan_sha256":digest(Path(root)/"transfer.json"),
            "target":saved["target"],"complete_audited_target_cohort":True,
            "zero_target_training_updates":True,"native_calls_by_report":0,
            "final_budget":calls,"final_endpoints":[r for r in summaries if r["budget"]==calls],
            "final_source_target_endpoints":[r for r in device_summaries if r["budget"]==calls],
            "final_learning_advantage_retention":[r for r in advantage if r["budget"]==calls],
            "cross_vendor_or_physical_speedup_claimed":False}
    _write_json_new(output/"summary.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--status",action="store_true")
    mode.add_argument("--run-job")
    mode.add_argument("--report")
    p.add_argument("--source-plan");p.add_argument("--target-json");p.add_argument("--authorize-calls",type=int)
    args=p.parse_args(argv)
    try:
        if args.prepare:
            if not args.source_plan or not args.target_json or args.authorize_calls is not None:
                raise ValueError("Prepare requires source plan and explicit target JSON; zero native authorization")
            result=prepare(args.source_plan,args.root,json.loads(_regular_file(Path(args.target_json)).read_text()))
        elif args.status:
            if args.authorize_calls is not None:raise ValueError("Status is source-only")
            saved,_,_,_=load(args.root)
            result={"jobs":[{"id":j["id"],"exists":Path(j["root"]).exists(),
                             "calls":j["plan"]["planned_max_original_vitis_calls"]} for j in saved["jobs"]],
                    "target_smoke_plan":str(Path(args.root).absolute()/"target_smoke_plan.json"),
                    "native_calls_by_status":0}
        elif args.run_job:result=run_job(args.root,args.run_job,args.authorize_calls)
        else:
            if args.authorize_calls is not None:raise ValueError("Report is read-only")
            result=report(args.root,args.report)
        print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False));return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as e:
        print(f"Transfer stopped: {e}",file=sys.stderr);return 2


if __name__=="__main__":
    raise SystemExit(main())
