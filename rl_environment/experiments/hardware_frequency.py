"""Separate prospective maximum-qualified-HLS-clock study, no tool launch."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from .hardware_campaign import _regular_file, _write_json_new, source_preflight
from .hardware_experiment import build_plan, _rebuild, _compatible_smoke_plan, experiment_status
from .hardware_followup import _audited_full
from .hardware_report import _csv, _treatment, _vendor_seconds
from ..reward import FREQUENCY_REFERENCE_NS
from ..evaluation.hardware_frequency import frequency_contract, paired_frequency_rows, summarize_frequency
from ..evaluation.hardware_statistics import PRIMARY_CONTRASTS
from ..evaluation.hardware_episodic_tables import episode_tables, window_tables
from .hardware_campaign import _read_jsonl

SCHEMA="fpgai-research/rl-frequency-study/v1"
BUDGET_KEYS=("frequency_smoke_calls","frequency_full_calls","frequency_reference_hls_calls","frequency_max_vivado_calls")

def _hash(path):
    return sha256(_regular_file(Path(path)).read_bytes()).hexdigest()

def _json(path):
    return json.loads(_regular_file(Path(path)).read_text())

def _options(plan):
    return {**plan["options"],"reward_mode":"dense_frequency","reward_reference_ns":FREQUENCY_REFERENCE_NS}

def prepare(source_plan,root):
    source_plan=Path(source_plan).expanduser().absolute()
    source=_json(source_plan)
    tasks=_rebuild(source)
    if (source["options"]["profile"],source["options"]["clock_regime"],source["options"]["reward_mode"])!=("full","search","dense_latency"):
        raise ValueError("Frequency study requires original learned-clock latency full study")
    smoke_source=_compatible_smoke_plan(source,tasks)
    smoke_tasks=_rebuild(smoke_source)
    if any(Path(j["root"]).exists() or Path(j["root"]).is_symlink() for p in (smoke_source,source) for j in p["jobs"]):
        raise ValueError("Frequency protocol must be registered before original native work")
    root=Path(root).expanduser().absolute()
    if root.exists() or root.is_symlink() or root.is_relative_to(Path(source["root"])):
        raise ValueError("Frequency root must be fresh and outside the native source study")
    root.mkdir(parents=True,exist_ok=False)
    files={}
    for kind,p,cohort in (("smoke",smoke_source,smoke_tasks),("full",source,tasks)):
        opts=_options(p)
        if kind=="full":opts["smoke_plan_file"]=str(root/"smoke_plan.json")
        plan=build_plan(cohort,tasks_path=p["tasks"],root=root/f"{kind}_native",source_sha=source["source_revision_sha"],**opts)
        if kind=="full":_compatible_smoke_plan(plan,cohort)
        receipt=source_preflight(cohort,clock_regime="search",reward_mode="dense_frequency",
            reward_reference_ns=FREQUENCY_REFERENCE_NS,calls_per_episode=plan["jobs"][0]["plan"]["original_vitis_calls_per_episode"],
            policy_plans=[j["plan"] for j in plan["jobs"]])
        if receipt["native_vitis_calls"]!=0 or Path(plan["root"]).exists():
            raise RuntimeError("Frequency preparation cannot allocate native evidence")
        file=root/f"{kind}_plan.json"; preflight=root/f"{kind}_source_preflight.json"
        _write_json_new(file,plan);_write_json_new(preflight,receipt)
        files[kind]={"plan_sha256":_hash(file),"preflight_sha256":_hash(preflight),"native_calls":plan["total_native_call_budget"]}
    result={"schema":SCHEMA,"root":str(root),"source_plan":str(source_plan),"source_plan_sha256":_hash(source_plan),
            "source_revision_sha":source["source_revision_sha"],"frequency_contract":frequency_contract(),
            "registrations":files,"frequency_smoke_calls":files["smoke"]["native_calls"],
            "frequency_full_calls":files["full"]["native_calls"],
            "frequency_reference_hls_calls":len(plan["registered_followup"]["reference_task_ids"]),
            "frequency_max_vivado_calls":plan["registered_followup"]["physical_max_vivado_calls"],
            "native_calls_by_prepare":0,"native_training_authorized":False}
    _write_json_new(root/"frequency.json",result)
    return result

def load(root):
    root=Path(root).expanduser().absolute()
    saved=_json(root/"frequency.json")
    if (saved["schema"]!=SCHEMA or saved["root"]!=str(root) or saved["frequency_contract"]!=frequency_contract()
        or _hash(saved["source_plan"])!=saved["source_plan_sha256"]):
        raise ValueError("Original frequency registration changed")
    source=_json(saved["source_plan"])
    original_tasks=_rebuild(source)
    smoke_source=_compatible_smoke_plan(source,original_tasks)
    plans={}
    for kind,p in (("smoke",smoke_source),("full",source)):
        reg=saved["registrations"][kind]
        file=root/f"{kind}_plan.json";receipt=root/f"{kind}_source_preflight.json"
        if _hash(file)!=reg["plan_sha256"] or _hash(receipt)!=reg["preflight_sha256"]:
            raise ValueError("Pinned frequency plan/preflight changed")
        plan=_json(file);tasks=_rebuild(plan);check=_json(receipt)
        opts=_options(p)
        if kind=="full":opts["smoke_plan_file"]=str(root/"smoke_plan.json")
        if (plan["options"]!=opts or plan["task_definitions"]!=p["task_definitions"]
            or plan["source_revision_sha"]!=saved["source_revision_sha"]
            or plan["total_native_call_budget"]!=reg["native_calls"]
            or plan["total_native_call_budget"]!=p["total_native_call_budget"]
            or plan["root"]!=str(root/f"{kind}_native")
            or check.get("status")!="SOURCE_PREFLIGHT_PASSED_NOT_NATIVE_QUALIFIED"
            or check.get("native_vitis_calls")!=0 or {x["task_id"] for x in check["tasks"]}!={t.id for t in tasks}):
            raise ValueError("Frequency protocol differs from original matched clock study")
        from ..evaluation.hardware_preflight_receipt import validate_preflight
        validate_preflight(check,plan)
        plans[kind]=plan
    _compatible_smoke_plan(plans["full"],_rebuild(plans["full"]))
    if (saved["frequency_smoke_calls"]!=plans["smoke"]["total_native_call_budget"]
        or saved["frequency_full_calls"]!=plans["full"]["total_native_call_budget"]
        or saved["frequency_reference_hls_calls"]!=len(plans["full"]["registered_followup"]["reference_task_ids"])
        or saved["frequency_max_vivado_calls"]!=plans["full"]["registered_followup"]["physical_max_vivado_calls"]):
        raise ValueError("Frequency budgets changed")
    return saved,source,plans

def report(root,output):
    saved,source,plans=load(root)
    frequency=plans["full"]
    _,fa,fjobs=_audited_full(frequency)
    _,la,ljobs=_audited_full(source)
    if fa["tool_identity"]!=la["tool_identity"]:raise ValueError("Frequency and latency study vendor identity differs")
    seeds=frequency["options"]["seeds"]
    tasks=frequency["registered_analysis"]["primary_test_task_ids"]
    calls=next(j["plan"]["original_vitis_calls_per_episode"] for j in frequency["jobs"] if j["plan"]["split"]=="test")
    rows=[]
    labels=sorted({_treatment(j) for j in frequency["jobs"] if j["plan"]["split"]=="test"})
    contrasts=tuple((label,"ppo") for label in labels if label!="ppo")+(("latency_ppo","frequency_ppo"),)
    for seed in seeds:
        for baseline,candidate in contrasts:
            aid=f"s{seed}_{'ppo' if baseline=='latency_ppo' else baseline}_test"
            bid=f"s{seed}_ppo_test"
            a=(ljobs if baseline=="latency_ppo" else fjobs)[aid]
            b=fjobs[bid]
            rows.extend(paired_frequency_rows({t:[x for x in a if x["task_id"]==t] for t in tasks},
                       {t:[x for x in b if x["task_id"]==t] for t in tasks},
                       seed=seed,split="test",baseline=baseline,candidate=candidate,calls=calls))
    summaries=[]
    for baseline,candidate in contrasts:
        for budget in range(1,calls+1):
            pairs=[r for r in rows if (r["baseline"],r["candidate"],r["budget"])==(baseline,candidate,budget)]
            stats=summarize_frequency(pairs,seeds=seeds,tasks=tasks,intervals=budget==calls and (baseline,candidate) in PRIMARY_CONTRASTS)
            if stats is None:raise ValueError("Incomplete registered frequency cohort")
            summaries.append({"baseline":baseline,"candidate":candidate,"budget":budget,**stats})
    # Validation learning curves use identical frozen checkpoint milestones,
    # never choose the final test checkpoint from these observations.
    val_tasks=[t["id"] for t in frequency["task_definitions"] if t["split"]=="validation"]
    train_count=max(frequency["registered_learning_curve"]["checkpoint_episodes"],default=0)
    learning=[]
    for count in frequency["registered_learning_curve"]["checkpoint_episodes"]:
        label="untrained_gnn" if count==0 else "ppo" if count==train_count else f"ppo_checkpoint_{count:04d}"
        pairs=[]
        for seed in seeds:
            aa=fjobs[f"s{seed}_untrained_gnn_validation"]
            bb=fjobs[f"s{seed}_{label}_validation"]
            pairs.extend(x for x in paired_frequency_rows(
                {t:[r for r in aa if r["task_id"]==t] for t in val_tasks},
                {t:[r for r in bb if r["task_id"]==t] for t in val_tasks},
                seed=seed,split="validation",baseline="untrained_gnn",candidate=label,calls=calls) if x["budget"]==calls)
        stats=summarize_frequency(pairs,seeds=seeds,tasks=val_tasks)
        if stats is None:raise ValueError("Incomplete frequency learning curve")
        learning.append({"checkpoint_completed_training_episodes":count,
                         "training_calls_per_seed":count*calls,
                         "checkpoint_selection_permitted":False,**stats})
    costs=[]; paper_episodes=[]; paper_steps=[]
    for job in frequency["jobs"]:
        native=fjobs[job["id"]]
        er,sr=episode_tables(job,_read_jsonl(Path(job["root"])/"episodes.jsonl"),native)
        paper_episodes.extend(er);paper_steps.extend(sr)
        costs.append({"job":job["id"],"seed":job["plan"]["seed"],"treatment":_treatment(job),
                      "split":job["plan"]["split"],"original_hls_calls":len(native),
                      "recorded_vendor_seconds":_vendor_seconds(native)})
    output=Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():raise FileExistsError("Frequency evidence output create-only")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent,prefix=".frequency-report-") as tmp:
        stage=Path(tmp)/"report";stage.mkdir()
        _csv(stage/"paired_frequency_budget_trials.csv",rows)
        _csv(stage/"frequency_budget_summary.csv",summaries)
        _csv(stage/"frequency_validation_learning_curve.csv",learning)
        _csv(stage/"frequency_native_costs_by_job.csv",costs)
        _csv(stage/"paper_episode_rewards.csv",paper_episodes)
        _csv(stage/"paper_episode_anytime.csv",paper_steps)
        _csv(stage/"paper_episode_blocks.csv",window_tables(paper_episodes))
        result={"schema":SCHEMA,"frequency_registration_sha256":_hash(Path(root)/"frequency.json"),
                "frequency_contract":frequency_contract(),"both_full_studies_audited":True,
                "final_budget":calls,"final_endpoints":[r for r in summaries if r["budget"]==calls],
                "primary_endpoints":[r for r in summaries if r["budget"]==calls and (r["baseline"],r["candidate"]) in PRIMARY_CONTRASTS],
                "validation_learning_curve":learning,"frequency_training_cost_separate":True,
                "native_calls_by_report":0,"physical_fmax_measured":False,"statistical_superiority_claimed":False}
        _write_json_new(stage/"summary.json",result)
        if output.exists() or output.is_symlink():raise FileExistsError("Frequency report appeared")
        stage.rename(output)
    return result

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True);p.add_argument("--source-plan")
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true");mode.add_argument("--status",action="store_true");mode.add_argument("--report")
    a=p.parse_args(argv)
    try:
        if a.prepare:
            if not a.source_plan:raise ValueError("Source full plan required")
            result=prepare(a.source_plan,a.root)
        elif a.status:
            saved,_,plans=load(a.root)
            result={"registration":saved,"smoke":experiment_status(plans["smoke"]),"full":experiment_status(plans["full"])}
        else:result=report(a.root,a.report)
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as e:
        print(f"Frequency study stopped: {e}",file=sys.stderr);return 2

if __name__=="__main__":
    raise SystemExit(main())
