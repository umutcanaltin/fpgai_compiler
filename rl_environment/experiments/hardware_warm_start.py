"""Matched heldout warm-start experiments, with exact native budgets and replay."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import shutil
import numpy as np
from .hardware_experiment import _rebuild, _full_acceptance, _check_full_launch, _case_tool_identity, audit_job, _compatible_smoke_plan, verify_smoke_acceptance
from .hardware_campaign import _environment, _policy_digest, _runtime_identity, _validate_frozen_checkpoint, _regular_file, _write_json_new
from ..agents.hardware_algorithms import create_hardware_method
from ..environments.hardware_gym import _validated_native_result
from ..environments.hardware_space import COMPUTE_KINDS
from ..infrastructure.hardware_native import execute_native_case, audit_native_case, planned_case
from ..evaluation.hardware_warm_start import (source_initialize, coordinate_refinement, frozen_refinement,
    bottleneck_refinement, random_source_pool, COLD_ARMS, MACRO_ARMS, BOTTLENECK_ARMS, POOL_ARMS,
    macro_variant_for_arm, macro_representation, architecture_key, adaptive_clock_refinement)
from ..evaluation.hardware_initializer_termination import termination_summary
from ..evaluation.hardware_qor_surrogate import fit as fit_surrogate, score as surrogate_score, model_digest as surrogate_digest
from ..evaluation.hardware_statistics import paired_budget_rows, summarize_budget
from ..evaluation.hardware_extended_efficiency import extended_efficiency_rows, summarize_extended_efficiency, amortization_rows
from ..evaluation.hardware_search_efficiency import efficiency_rows, summarize_efficiency, TARGET_FACTORS
from .hardware_warm_recovery import exclusive_job, completed_task_prefix, authorized_task_segment
from .hardware_report import _csv, _vendor_seconds
from ..reward import hardware_trial_reward

SCHEMA="fpgai-research/rl-warm-start/v1"


def _canonical(value):
    return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))


def _digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _json(path):
    return json.loads(_regular_file(Path(path)).read_text())


def _registration(saved, root):
    tasks=_rebuild(saved)
    reg=saved["registered_warm_start"]
    if not reg["enabled"]:raise ValueError("Warm start requires registered learned-clock latency study")
    root=Path(root).expanduser().absolute()
    if root.is_symlink() or root.resolve().is_relative_to(Path(saved["root"]).resolve()) or Path(saved["root"]).resolve().is_relative_to(root.resolve()):
        raise ValueError("Warm-start root must be outside immutable main native study")
    return root,tasks,reg


def _sources(saved,tasks,acceptance):
    # All training and validation jobs across seeds must audit before heldout work.
    for job in saved["jobs"]:
        if job["plan"]["split"] not in ("train","validation"):continue
        audit_job(job,tasks)
        from .hardware_campaign import _read_jsonl
        if _case_tool_identity(_read_jsonl(Path(job["root"])/"trials.jsonl"))!=acceptance["tool_identity"]:
            raise ValueError("Warm-start prerequisite vendor identity differs")
    split=saved["registered_warm_start"]["split"]
    return {seed:next(j for j in saved["jobs"] if j["id"]==f"s{seed}_ppo_{split}") for seed in saved["options"]["seeds"]}


def _agent(saved,tasks,job,source_job,macro_checkpoint=None):
    p=source_job["plan"]
    variant=macro_variant_for_arm(job["arm"])
    agent=create_hardware_method("ppo",seed=job["seed"],hidden=p["hidden"],ppo_epochs=p["ppo_epochs"],ppo_clip=p["ppo_clip"],
        **macro_representation(p,variant))
    initial=_policy_digest(agent)
    manifest=None
    if job["arm"].startswith("trained_") or job["arm"] in MACRO_ARMS:
        checkpoint=macro_checkpoint if job["arm"] in MACRO_ARMS else p["checkpoint_loaded_for_frozen_evaluation"]
        if checkpoint is None:raise ValueError("Missing audited macro checkpoint")
        manifest=agent.load_private(checkpoint,load_optimizer=False)
        _validate_frozen_checkpoint(manifest,plan=p,schedule=[t for t in tasks if t.split==p["split"]],source_rev=saved["source_revision_sha"])
        if manifest["initial_policy_sha256"]!=initial or manifest["seed"]!=job["seed"] or manifest["reward_mode"]!=saved["options"]["reward_mode"]:
            raise ValueError("Warm-start checkpoint initialization/objective mismatch")
        if job["arm"] in MACRO_ARMS and (manifest.get("learning_mode")!="terminal_reward_source_macro"
                or manifest.get("representation_variant")!=variant):
            raise ValueError("Warm-start checkpoint initialization/objective mismatch")
    if "source_family" in job:
        from ..evaluation.hardware_family_transfer import verify_family_job
        reg=saved["registered_family_transfer"]
        verify_family_job(reg,job,saved["operator_family_by_task"],training=False)
        registered=next(j for j in reg["training_jobs"] if j["id"]==job["training_job_id"])
        if (manifest is None or manifest.get("training_source_family")!=job["source_family"]
                or manifest.get("actual_training_task_ids")!=sorted(job["training_task_ids"])
                or set(manifest["training_graph_sha256_by_task"])!=set(job["training_task_ids"])
                or manifest.get("registered_macro_job_sha256")!=_digest(registered)):
            raise ValueError("Family-transfer checkpoint training exposure mismatch")
    return agent,{"initial_policy_sha256":initial,"frozen_policy_sha256":_policy_digest(agent),"checkpoint_manifest":manifest}


def _episode(saved,job,task,agent,root,*,run,acceptance,calls,surrogate=None):
    opts=saved["options"]
    env=_environment(task,root=root/"source_only",calls_per_episode=calls,native=False,
        vitis=opts["vitis"],timeout=opts["timeout"],clock_regime="search",
        reward_mode=opts["reward_mode"],reward_reference_ns=opts["reward_reference_ns"])
    try:
        # Seed is identical across arms for each task. No test-time weight update.
        seed=int.from_bytes(sha256(f"{job['seed']}:{task.id}".encode()).digest()[:8],"big")
        rng=np.random.default_rng(seed)
        obs,_=env.reset(seed=seed)
        frozen=_policy_digest(agent)
        depth=min(32,max(4,2*sum(op.kind in COMPUTE_KINDS for op in env.initial.model.operators)))
        pool_receipt=None
        if job["arm"] in COLD_ARMS:
            state,trace=env.initial,[]
        elif job["arm"] in POOL_ARMS:
            from ..evaluation.hardware_preflight_receipt import SOURCE_POOL_SIZE,source_pool_seed
            pool_seed=source_pool_seed(job["seed"],task.id)
            pool=random_source_pool(env,edits=depth,seed=pool_seed,pool_size=SOURCE_POOL_SIZE)
            if job["arm"]=="surrogate_init_search":
                if surrogate is None:raise ValueError("Missing audited supervised model")
                model,identity=surrogate
                scores=[surrogate_score(model,v[2],opts["reward_reference_ns"]) for v in pool]
                chosen=max(range(len(pool)),key=lambda i:(scores[i]["ranking_utility"],-i))
                if surrogate_digest(model)!=identity["weights_sha256"]:raise ValueError("Supervised model changed during inference")
            else:scores=[None]*len(pool);chosen=0
            state,trace,_=pool[chosen];env.current=state
            pool_receipt={"pool_seed":pool_seed,"selected_index":chosen,"candidates":[{"state_sha256":v[0].state_sha256,
                "source_edits":v[1],"prediction":scores[i]} for i,v in enumerate(pool)],"native_calls_by_pool":0}
        else:
            state,trace=source_initialize(env,agent,obs,edits=depth,allow_stop=True)
        initial=_canonical({"schema":SCHEMA,"task_id":task.id,"arm":job["arm"],"initial_state_sha256":env.initial.state_sha256,
            "suggested_state_sha256":state.state_sha256,"suggested_clock_ns":state.clock_ns,
            "suggested_requests":[asdict(x) for x in state.requests],"source_edits":trace,
            "max_source_edits":0 if job["arm"] in COLD_ARMS else depth,"native_calls_before_suggestion":0,
            "source_legal_not_native_qualified":True,"source_pool":pool_receipt,
            "initializer_termination":termination_summary(trace,depth,require_complete=False) if job["arm"] not in COLD_ARMS|POOL_ARMS else None})
        if run:
            root.mkdir(parents=True,exist_ok=False)
            _write_json_new(root/"initialization.json",initial)
        elif _json(root/"initialization.json")!=initial:
            raise ValueError("Warm-start source-only trajectory does not replay")
        best_state=None;best_audit=None;best=None;rows=[]
        proposal=None
        for step in range(calls):
            if step:
                if job["arm"]!="trained_init_policy":
                    env.current=best_state or state
                    env.last_audit=best_audit if best_state is not None else env.last_audit
                obs=env._observation()
                if job["arm"]=="trained_init_policy":state,proposal=frozen_refinement(env,obs,agent)
                else:
                    probe=adaptive_clock_refinement(env,obs,rows)
                    if probe is not None:state,proposal=probe
                    elif job["arm"] in BOTTLENECK_ARMS:state,proposal=bottleneck_refinement(env,obs,rng)
                    else:state,proposal=coordinate_refinement(env,obs,rng)
            if state.state_sha256 in env.visited:raise ValueError("Repeated synthesized warm-start state")
            case=root/f"case_{step:04d}"
            planned=planned_case(state,env.samples)
            if run:
                first=execute_native_case(case,state,env.samples,vitis=opts["vitis"],timeout_seconds=opts["timeout"])
            audit=audit_native_case(case,state,env.samples)
            if run and first!=audit:raise ValueError("Original warm-start native execution/replay differ")
            _validated_native_result(audit,case=case,state=state,plan=planned)
            if _case_tool_identity([{"native_case":str(case)}])!=acceptance["tool_identity"]:
                raise ValueError("Warm-start original tool differs from accepted smoke")
            latency=audit["hls_estimated_latency_ns"];prior=best
            if audit["qualified"] and (best is None or latency<best):
                best,best_state,best_audit=latency,state,audit
            reward=hardware_trial_reward(mode=env.reward_mode,previous_best_ns=prior,updated_best_ns=best,
                qualified=audit["qualified"],evaluated_latency_ns=latency,reference_ns=env.reward_reference_ns,
                evaluated_clock_ns=state.clock_ns)
            env.calls+=1;env.visited.add(state.state_sha256);env.current=state;env.last_audit=audit;env.best_latency_ns=best
            env.history.append({"action_index":proposal["action_index"] if proposal else 0,"clock_ns":state.clock_ns,
                "audit":audit,"reward":reward,"best_ns":best})
            row=_canonical({"schema":SCHEMA,"task_id":task.id,"step":step,"native_case":str(case),
                "state_sha256":state.state_sha256,"architecture_without_clock_sha256":architecture_key(state),
                "requested_clock_ns":state.clock_ns,"proposal":proposal,
                "qualified":audit["qualified"],"qualified_latency_ns":latency,"best_qualified_latency_ns":best,
                "native_audit":audit})
            file=root/f"trial_{step:04d}.json"
            if run:_write_json_new(file,row)
            elif _json(file)!=row:raise ValueError("Warm-start original trial differs from independent source/native replay")
            rows.append(row)
        if _policy_digest(agent)!=frozen:raise ValueError("Heldout initializer/refinement changed frozen policy")
        if set(p.name for p in root.iterdir())!={"initialization.json",*(f"case_{i:04d}" for i in range(calls)),*(f"trial_{i:04d}.json" for i in range(calls))}:
            raise ValueError("Unexpected warm-start episode artifacts or budget")
        return rows
    finally:env.close()


def _job(saved,root,tasks,reg,job,acceptance,source_job,*,run,macro_checkpoint=None,
         authorize=None,resume=False,segment=None,surrogate=None):
    dest=root/job["id"]
    if dest.is_symlink():raise ValueError("Unsafe warm-start job root")
    agent,identity=_agent(saved,tasks,job,source_job,macro_checkpoint=macro_checkpoint)
    if job["arm"]=="surrogate_init_search" and surrogate is None:raise ValueError("Missing supervised training replay")
    if surrogate is not None and job["arm"]!="surrogate_init_search":raise ValueError("Unexpected surrogate for non-supervised arm")
    meta=_canonical({"schema":SCHEMA,"plan_sha256":_digest(saved),"job":job,"runtime":_runtime_identity(),
                    "policy":identity,"native_budget":job["native_calls"],
                    "supervised_model":surrogate[1] if surrogate is not None else None})
    ids=job["task_ids"];calls=job["calls_per_task"]
    if job["native_calls"]!=len(ids)*calls:raise ValueError("Warm-start job budget changed")
    if not run or resume:
        if _json(dest/"job.json")!=meta:raise ValueError("Warm-start original job provenance changed")
        start=completed_task_prefix(dest,ids,calls)
    else:
        if dest.exists() or dest.is_symlink():raise FileExistsError("Original warm job already exists")
        start=0
    if run:
        stop=authorized_task_segment(len(ids),start,calls,authorize,segment)
        _check_full_launch(acceptance,vitis=saved["options"]["vitis"],root=dest,calls=authorize)
        if not resume:
            dest.mkdir(parents=True,exist_ok=False)
            _write_json_new(dest/"job.json",meta)
    else:
        if start!=len(ids):raise ValueError("Warm-start job not independently complete")
        stop=start
    by_task={t.id:t for t in tasks};rows={}
    # Reconstruct each original source and native case before any new work.
    for i,task_id in enumerate(ids[:stop]):
        if (dest/task_id).is_symlink():raise ValueError("Unsafe warm-start episode root")
        rows[task_id]=_episode(saved,job,by_task[task_id],agent,dest/task_id,run=run and i>=start,
                               acceptance=acceptance,calls=calls,surrogate=surrogate)
        if run and i>=start:
            print(json.dumps({"warm_job":job["id"],"completed_tasks":i+1,"total_tasks":len(ids)}),file=sys.stderr,flush=True)
    if completed_task_prefix(dest,ids,calls)!=stop:
        raise ValueError("Unexpected warm-start job artifacts")
    return rows


def _acceptance(saved,tasks):
    return (_full_acceptance(saved,tasks) if saved["options"]["profile"]=="full"
            else verify_smoke_acceptance(saved))


def _macro_checkpoints(saved,tasks,reg,root,acceptance,sources,*,supervised_seeds=(),diagnostics=None):
    from .hardware_macro_training import audit
    checkpoints={};surrogates={}
    for job in reg["macro_training_jobs"]:
        seed=job["seed"];variant=job["representation_variant"]
        corpus=[] if seed in supervised_seeds and variant=="full" else None
        rows=[] if diagnostics is not None else None
        receipt=audit(saved,tasks,job,sources[seed],root,acceptance,collector=corpus,diagnostics=rows)
        if diagnostics is not None:diagnostics.extend(rows)
        checkpoints[seed,variant]=receipt["checkpoint"]
        if corpus is not None:
            surrogates[seed]=fit_surrogate(corpus,seed=seed,reference_ns=saved["options"]["reward_reference_ns"])
    return checkpoints,surrogates


def _checkpoint_for(checkpoints,job):
    return checkpoints[job["seed"],macro_variant_for_arm(job["arm"])]


def _warm_smoke(saved,tasks,root,smoke_root,*,measurements=None):
    if saved["options"]["profile"]=="smoke":
        if smoke_root is not None:raise ValueError("Smoke cannot depend on another warm smoke")
        return None
    if smoke_root is None:raise ValueError("Full warm-start requires separate audited warm smoke root")
    smoke=_compatible_smoke_plan(saved,tasks)
    smoke_root,smoke_tasks,reg=_registration(smoke,smoke_root)
    if smoke_root.resolve()==root.resolve() or smoke_root.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(smoke_root.resolve()):
        raise ValueError("Full and warm smoke roots must be disjoint")
    acceptance=_acceptance(smoke,smoke_tasks)
    sources=_sources(smoke,smoke_tasks,acceptance)
    checkpoints,surrogates=_macro_checkpoints(smoke,smoke_tasks,reg,smoke_root,acceptance,sources,supervised_seeds=smoke["options"]["seeds"])
    for job in reg["jobs"]:
        _job(smoke,smoke_root,smoke_tasks,reg,job,acceptance,sources[job["seed"]],run=False,macro_checkpoint=_checkpoint_for(checkpoints,job),
             surrogate=surrogates.get(job["seed"]) if job["arm"]=="surrogate_init_search" else None)
    if measurements is not None:
        from .hardware_experiment import _case_bytes
        def pair(case):
            record=_json(case/"vitis_invocation.json")
            return (_case_bytes(case),record.get("duration_seconds"))
        measurements["macro_training"]=[pair(smoke_root/j["id"]/f"episode_{i:06d}"/"case") for j in reg["macro_training_jobs"] for i in range(j["native_calls"])]
        measurements["evaluation"]=[pair(smoke_root/j["id"]/task_id/f"case_{i:04d}") for j in reg["jobs"] for task_id in j["task_ids"] for i in range(j["calls_per_task"])]
        if sum(map(len,measurements.values()))!=reg["max_native_calls"]:raise ValueError("Original warm smoke measurement budget differs")
    return {"root":str(smoke_root),"plan_sha256":_digest(smoke),"native_calls":reg["max_native_calls"]}


def run_job(saved,root,ident,authorize,*,smoke_root=None,resume=False,segment=None):
    root,tasks,reg=_registration(saved,root)
    job=next((x for x in reg["jobs"] if x["id"]==ident),None)
    if job is None or type(authorize) is not int or authorize<=0 or type(resume) is not bool:
        raise ValueError("Exact registered warm-start job budget required")
    if not resume:
        authorized_task_segment(len(job["task_ids"]),0,job["calls_per_task"],authorize,segment)
        if (root/ident).exists() or (root/ident).is_symlink():raise FileExistsError("Warm-start job already attempted; explicit resume required")
    _warm_smoke(saved,tasks,root,smoke_root)
    acceptance=_acceptance(saved,tasks)
    sources=_sources(saved,tasks,acceptance)
    checkpoints,surrogates=_macro_checkpoints(saved,tasks,reg,root,acceptance,sources,
        supervised_seeds=[job["seed"]] if job["arm"]=="surrogate_init_search" else ())
    source_job=sources[job["seed"]];surrogate=surrogates.get(job["seed"])
    with exclusive_job(root,ident):
        rows=_job(saved,root,tasks,reg,job,acceptance,source_job,run=True,macro_checkpoint=_checkpoint_for(checkpoints,job),
                  authorize=authorize,resume=resume,segment=segment,surrogate=surrogate)
        completed=sum(map(len,rows.values()))
        if completed<job["native_calls"]:
            return {"status":"PAUSED_AT_COMPLETED_TASK_BOUNDARY","job":ident,"original_native_calls":completed,
                    "remaining_native_calls":job["native_calls"]-completed}
        replay=_job(saved,root,tasks,reg,job,acceptance,source_job,run=False,macro_checkpoint=_checkpoint_for(checkpoints,job),surrogate=surrogate)
        if rows!=replay:raise ValueError("Warm-start job independent replay differs")
        return {"status":"AUDITED_COMPLETE","job":ident,"original_native_calls":completed}


def run_macro_training(saved,root,ident,authorize,*,smoke_root=None,resume=False,segment=None):
    from .hardware_macro_training import train
    root,tasks,reg=_registration(saved,root)
    job=next((x for x in reg["macro_training_jobs"] if x["id"]==ident),None)
    if job is None:raise ValueError("Unknown registered macro training job")
    _warm_smoke(saved,tasks,root,smoke_root)
    acceptance=_acceptance(saved,tasks)
    source=_sources(saved,tasks,acceptance)[job["seed"]]
    with exclusive_job(root,ident):
        return train(saved,tasks,job,source,root,acceptance,authorize,resume=resume,segment=segment)


def report(saved,root,output,*,smoke_root=None):
    root,tasks,reg=_registration(saved,root);acceptance=_acceptance(saved,tasks)
    smoke_receipt=_warm_smoke(saved,tasks,root,smoke_root)
    sources=_sources(saved,tasks,acceptance)
    diagnostics=[]
    checkpoints,surrogates=_macro_checkpoints(saved,tasks,reg,root,acceptance,sources,supervised_seeds=saved["options"]["seeds"],diagnostics=diagnostics)
    from ..evaluation.hardware_macro_diagnostics import summarize_macro_training
    training_curves=summarize_macro_training(reg["macro_training_jobs"],diagnostics)
    runs={}
    for job in reg["jobs"]:
        runs[job["id"]]=_job(saved,root,tasks,reg,job,acceptance,sources[job["seed"]],run=False,macro_checkpoint=_checkpoint_for(checkpoints,job),
            surrogate=surrogates.get(job["seed"]) if job["arm"]=="surrogate_init_search" else None)
    # Both source-pool arms must see the same candidates before native feedback.
    from ..evaluation.hardware_qor_diagnostics import pool_diagnostics,summarize_diagnostics
    pool_rows=[];qor_rows=[]
    for seed in saved["options"]["seeds"]:
        for task_id in reg["jobs"][0]["task_ids"]:
            a=_json(root/f"s{seed}_random_pool_init_search"/task_id/"initialization.json")["source_pool"]
            b=_json(root/f"s{seed}_surrogate_init_search"/task_id/"initialization.json")["source_pool"]
            def identities(pool):return [(x["state_sha256"],x["source_edits"]) for x in pool["candidates"]]
            if a["pool_seed"]!=b["pool_seed"] or identities(a)!=identities(b) or a["selected_index"]!=0:
                raise ValueError("Random and supervised arms received different source pools")
            qor_rows.extend(pool_diagnostics(a,b,runs[f"s{seed}_random_pool_init_search"][task_id][0],
                runs[f"s{seed}_surrogate_init_search"][task_id][0],seed=seed,task_id=task_id,reference_ns=saved["options"]["reward_reference_ns"]))
            pool_rows.append({"seed":seed,"task_id":task_id,"candidate_count":len(a["candidates"]),
                "distinct_states":len({x["state_sha256"] for x in a["candidates"]}),"surrogate_selected_index":b["selected_index"]})
    curves=[];application_curves=[];application_extended=[];eff=[];summaries=[];extended=[];equal_summary=[];strata_summary=[]
    primary_ids=reg["primary_task_ids"];application_ids=reg["secondary_application_task_ids"]
    qor_summaries={name:summarize_diagnostics([r for r in qor_rows if r["task_id"] in ids],seeds=saved["options"]["seeds"],tasks=ids)
        for name,ids in (("base",primary_ids),("trained_application",application_ids)) if ids}
    calls=reg["calls_per_task"];long_calls=reg["extended_cold_calls_per_task"]
    contrasts=[("cold_search",arm) for arm in ("untrained_init_search","trained_init_search","trained_init_policy","macro_trained_init_search","cold_bottleneck")]
    contrasts.extend([("untrained_init_search","trained_init_search"),("untrained_init_search","macro_trained_init_search"),
                      ("trained_init_policy","trained_init_search"),("trained_init_search","macro_trained_init_search"),
                      ("cold_bottleneck","untrained_init_bottleneck"),("cold_bottleneck","macro_trained_init_bottleneck"),
                      ("untrained_init_bottleneck","macro_trained_init_bottleneck"),("macro_trained_init_search","macro_trained_init_bottleneck"),
                      ("cold_search","random_pool_init_search"),("cold_search","surrogate_init_search"),
                      ("random_pool_init_search","surrogate_init_search"),("surrogate_init_search","macro_trained_init_search"),
                      ("cold_search","macro_no_message_passing_search"),("cold_search","macro_no_contract_features_search")])
    contrasts.extend(tuple(pair) for pair in reg["macro_representation_ablations"]["secondary_contrasts"])
    from ..evaluation.hardware_latency_decomposition import decompose_pair,summarize_decomposition
    decomposition=[]
    for seed in saved["options"]["seeds"]:
        for baseline,candidate in contrasts:
            a,b=(runs[f"s{seed}_{arm}"] for arm in (baseline,candidate))
            for ids,curve_rows,long_rows in ((primary_ids,curves,extended),(application_ids,application_curves,application_extended)):
                if not ids:continue
                aa,bb=({k:v[k] for k in ids} for v in (a,b))
                for task_id in ids:
                    for budget in sorted({1,calls}):
                        decomposition.append(decompose_pair(aa[task_id],bb[task_id],seed=seed,task_id=task_id,
                            baseline=baseline,candidate=candidate,budget=budget,cohort="base" if ids is primary_ids else "trained_application"))
                curve_rows.extend(paired_budget_rows({k:v[:calls] for k,v in aa.items()},{k:v[:calls] for k,v in bb.items()},
                    seed=seed,split=reg["split"],baseline_label=baseline,candidate_label=candidate,calls=calls))
                if baseline in COLD_ARMS and candidate not in COLD_ARMS:
                    long_rows.extend(extended_efficiency_rows(aa,bb,seed=seed,split=reg["split"],baseline=baseline,candidate=candidate,
                        baseline_calls=long_calls,candidate_calls=calls))
    seeds=saved["options"]["seeds"];tasks_ids=primary_ids
    for baseline,candidate in contrasts:
        for budget in range(1,calls+1):
            values=[r for r in curves if (r["baseline"],r["candidate"],r["budget"])==(baseline,candidate,budget)]
            primary=[baseline,candidate] in reg["primary_hybrid_contrasts"] and budget==calls and reg["split"]=="test"
            stats=summarize_budget(values,expected_seeds=seeds,expected_tasks=tasks_ids,request_intervals=primary)
            if stats is None:raise ValueError("Incomplete equal-budget warm-start cohort")
            equal_summary.append({"baseline":baseline,"candidate":candidate,"budget":budget,"primary":primary,**stats})
            if budget==calls and [baseline,candidate] in reg["primary_hybrid_contrasts"]:
                for dimension,labels in (("ordered_topology",saved["heldout_topology_stratum_by_task"]),("operator_family",saved["operator_family_by_task"])):
                    for label in sorted({labels[k] for k in tasks_ids}):
                        subset=[k for k in tasks_ids if labels[k]==label]
                        stats=summarize_budget([r for r in values if r["task_id"] in subset],expected_seeds=seeds,expected_tasks=subset,request_intervals=False)
                        strata_summary.append({"baseline":baseline,"candidate":candidate,"budget":budget,"dimension":dimension,"stratum":label,**stats})
    extended_summary=[]
    for baseline,candidate in sorted({(x["baseline"],x["candidate"]) for x in extended}):
        for factor in TARGET_FACTORS:
            stats=summarize_extended_efficiency([x for x in extended if (x["baseline"],x["candidate"],x["target_factor"])==(baseline,candidate,factor)],
                expected_seeds=seeds,expected_tasks=tasks_ids)
            extended_summary.append({"baseline":baseline,"candidate":candidate,"target_factor":factor,**stats})
    training_costs=[]
    for seed in seeds:
        train_job=next(j for j in reg["macro_training_jobs"] if j["seed"]==seed and j["representation_variant"]=="full")
        incremental=next(j for j in saved["jobs"] if j["id"]==f"s{seed}_ppo_train")
        from .hardware_campaign import _read_jsonl
        inc_trials=_read_jsonl(Path(incremental["root"])/"trials.jsonl")
        macro_trials=[{"native_case":str(root/train_job["id"]/f"episode_{i:06d}"/"case")} for i in range(train_job["native_calls"])]
        training_costs.extend([{"seed":seed,"kind":"incremental","native_calls":len(inc_trials),"vendor_seconds":_vendor_seconds(inc_trials)},
            {"seed":seed,"kind":"macro","native_calls":len(macro_trials),"vendor_seconds":_vendor_seconds(macro_trials)},
            {"seed":seed,"kind":"supervised_shared_macro_labels","native_calls":len(macro_trials),"vendor_seconds":_vendor_seconds(macro_trials),
             "additional_native_calls":0,"not_additive_to_macro_budget":True,**surrogates[seed][1]}])
        for variant_job in reg["macro_training_jobs"]:
            if variant_job["seed"]!=seed or variant_job["representation_variant"]=="full":continue
            original=[{"native_case":str(root/variant_job["id"]/f"episode_{i:06d}"/"case")} for i in range(variant_job["native_calls"])]
            training_costs.append({"seed":seed,"kind":"macro_"+variant_job["representation_variant"],"native_calls":len(original),"vendor_seconds":_vendor_seconds(original)})
    amortization=amortization_rows(extended,training_costs,expected_seeds=seeds,expected_tasks=tasks_ids)
    eff=efficiency_rows(curves,calls=reg["calls_per_task"])
    for baseline,candidate in sorted({(x["baseline"],x["candidate"]) for x in eff}):
        for factor in TARGET_FACTORS:
            stats=summarize_efficiency([x for x in eff if (x["baseline"],x["candidate"],x["target_factor"])==(baseline,candidate,factor)],
                expected_seeds=saved["options"]["seeds"],expected_tasks=primary_ids)
            if stats is None:raise ValueError("Incomplete matched warm-start cohort")
            summaries.append({"baseline":baseline,"candidate":candidate,"target_factor":factor,**stats})
    from ..evaluation.hardware_anytime import anytime_rows,summarize_anytime
    anytime=[];anytime_summary=[]
    for cohort,ids,curve_rows in (("base",primary_ids,curves),("trained_application",application_ids,application_curves)):
        if not ids:continue
        for baseline,candidate in contrasts:
            values=anytime_rows([r for r in curve_rows if (r["baseline"],r["candidate"])==(baseline,candidate)],calls=calls)
            stats=summarize_anytime(values,expected_seeds=seeds,expected_tasks=ids)
            if stats is None:raise ValueError("Incomplete matched anytime cohort")
            anytime.extend({**r,"cohort":cohort} for r in values)
            anytime_summary.append({"cohort":cohort,"baseline":baseline,"candidate":candidate,**stats})
    application_summary=[]
    for task_id in application_ids:
        for baseline,candidate in contrasts:
            vals=[r for r in application_curves if (r["task_id"],r["baseline"],r["candidate"],r["budget"])==(task_id,baseline,candidate,calls)]
            stats=summarize_budget(vals,expected_seeds=seeds,expected_tasks=[task_id],request_intervals=False)
            if stats is None:raise ValueError("Incomplete secondary trained application cohort")
            application_summary.append({"task_id":task_id,"baseline":baseline,"candidate":candidate,"budget":calls,**stats})
    from ..evaluation.hardware_warm_publication import architecture_row, write_figures
    architecture_rows=[]
    for job in reg["jobs"]:
        for task_id,rows in runs[job["id"]].items():
            init=_json(root/job["id"]/task_id/"initialization.json")
            architecture_rows.append({**architecture_row(job,task_id,init,rows,vendor_seconds=_vendor_seconds(rows)),
                "workload_cohort":"trained_application_secondary" if task_id in application_ids else "primary_base_catalog"})
    output=Path(output).expanduser().absolute()
    if output.is_symlink() or any(output.resolve().is_relative_to(x.resolve()) for x in (root,Path(saved["root"]),*( [Path(smoke_root)] if smoke_root else []))):
        raise ValueError("Report must be outside original native evidence roots")
    output.mkdir(parents=True,exist_ok=False)
    _csv(output/"matched_budget_curves.csv",curves);_csv(output/"search_efficiency_trials.csv",eff)
    _csv(output/"search_efficiency_summary.csv",summaries)
    _csv(output/"equal_budget_summary.csv",equal_summary)
    _csv(output/"heldout_strata.csv",strata_summary)
    _csv(output/"extended_budget_trials.csv",extended)
    _csv(output/"extended_budget_summary.csv",extended_summary)
    _csv(output/"training_costs.csv",training_costs)
    _csv(output/"macro_training_diagnostics.csv",diagnostics)
    _csv(output/"macro_training_pass_curves.csv",training_curves)
    _csv(output/"training_amortization.csv",amortization)
    _csv(output/"source_candidate_pools.csv",pool_rows)
    decomposition_summary=summarize_decomposition(decomposition,seeds=seeds,cohorts={"base":primary_ids,"trained_application":application_ids})
    _csv(output/"anytime_trials.csv",anytime)
    _csv(output/"anytime_summary.csv",anytime_summary)
    _csv(output/"latency_decomposition_trials.csv",decomposition)
    _csv(output/"latency_decomposition_summary.csv",decomposition_summary)
    _csv(output/"frozen_qor_predictions.csv",qor_rows)
    _csv(output/"frozen_qor_calibration.csv",[{"cohort":name,**row} for name,v in qor_summaries.items() for row in v["calibration_bins"]])
    _csv(output/"frozen_qor_metrics.csv",[{"cohort":name,**row} for name,v in qor_summaries.items() for row in v["arm_metrics"]])
    if application_ids:
        _csv(output/"application_budget_curves.csv",application_curves)
        _csv(output/"application_final_budget_summary.csv",application_summary)
        _csv(output/"application_extended_budget_trials.csv",application_extended)
    _csv(output/"architecture_and_native_costs.csv",architecture_rows)
    figures=write_figures(output,equal_summary,extended_summary,primary_contrasts=reg["primary_hybrid_contrasts"],split=reg["split"])
    result={"schema":SCHEMA,"complete_matched_cohort":True,"original_native_calls":reg["max_native_calls"],
            "native_calls_by_report":0,"macro_training_native_calls":reg["macro_training_native_calls"],
            "evaluation_native_calls":reg["evaluation_native_calls"],"endpoints":summaries,"split":reg["split"],
            "extended_budget_endpoints":extended_summary,"training_amortization":amortization,
            "supervised_training_receipts":[{"seed":seed,**surrogates[seed][1]} for seed in seeds],
            "publication_figures":figures,"architecture_summary_rows":len(architecture_rows),
            "secondary_frozen_qor_diagnostics":qor_summaries,
            "secondary_latency_decomposition":decomposition_summary,
            "secondary_anytime_endpoints":anytime_summary,
            "macro_training_diagnostic_rows":len(diagnostics),"macro_training_pass_curves":training_curves,
            "primary_base_task_ids":primary_ids,"secondary_application_task_ids":application_ids,
            "secondary_application_endpoints":application_summary,"native_application_classification_accuracy_measured":False,
            "equal_budget_primary_endpoints":[r for r in equal_summary if r["primary"]],
            "warm_smoke_acceptance":smoke_receipt,"global_optimum_claimed":False}
    _write_json_new(output/"summary.json",result);return result


def _status_row(root,job,*,training):
    dest=root/job["id"]
    if not dest.exists() and not dest.is_symlink():
        return {**job,"status":"FRESH","remaining_native_calls":job["native_calls"]}
    try:
        if training:
            from .hardware_warm_recovery import macro_inventory
            return {**job,**macro_inventory(dest,job["native_calls"])}
        else:
            n=completed_task_prefix(dest,job["task_ids"],job["calls_per_task"])
            done=n*job["calls_per_task"]
        return {**job,"status":"COMPLETE_INVENTORY_REQUIRES_AUDIT" if done==job["native_calls"] else "PREFIX_REQUIRES_AUDIT",
                "completed_native_call_inventory":done,"remaining_native_calls":job["native_calls"]-done}
    except (ValueError,OSError) as exc:
        return {**job,"status":"BLOCKED_PARTIAL_OR_UNSAFE","reason":str(exc),"remaining_native_calls":None}


def run_phase(saved,root,phase,authorize,*,smoke_root=None):
    """Foreground phase with exact fresh budgets and no implicit partial retry.

    A single invocation shares prerequisite replay across all jobs; no
    cross-phase native calls are implicitly authorized.
    """
    from .hardware_macro_training import train as train_macro, audit as audit_macro
    from ..evaluation.hardware_warm_phase import phase_schedule
    root,tasks,reg=_registration(saved,root)
    if phase not in ("train","evaluate"):raise ValueError("Unknown warm phase")
    training=phase=="train"
    jobs=reg["macro_training_jobs"] if training else reg["jobs"]
    complete,fresh,total=phase_schedule([_status_row(root,j,training=training) for j in jobs],authorize=authorize)
    _warm_smoke(saved,tasks,root,smoke_root)
    acceptance=_acceptance(saved,tasks)
    sources=_sources(saved,tasks,acceptance)
    checkpoints,surrogates=({}, {}) if training else _macro_checkpoints(
        saved,tasks,reg,root,acceptance,sources,supervised_seeds=saved["options"]["seeds"])
    def replay(job):
        if training:return audit_macro(saved,tasks,job,sources[job["seed"]],root,acceptance)
        rows=_job(saved,root,tasks,reg,job,acceptance,sources[job["seed"]],run=False,
            macro_checkpoint=_checkpoint_for(checkpoints,job),surrogate=surrogates.get(job["seed"]) if job["arm"]=="surrogate_init_search" else None)
        return {"status":"AUDITED_COMPLETE","job":job["id"],"original_native_calls":sum(map(len,rows.values()))}
    by_id={j["id"]:j for j in jobs}
    receipts=[]
    for item in complete:
        job=by_id[item["id"]]
        with exclusive_job(root,job["id"]):receipts.append(replay(job))
    if total:_check_full_launch(acceptance,vitis=saved["options"]["vitis"],root=root,calls=total)
    for item in fresh:
        job=by_id[item["id"]]
        with exclusive_job(root,job["id"]):
            if (root/job["id"]).exists() or (root/job["id"]).is_symlink():
                raise FileExistsError("Phase job appeared after prospective admission")
            if training:
                result=train_macro(saved,tasks,job,sources[job["seed"]],root,acceptance,job["native_calls"])
            else:
                rows=_job(saved,root,tasks,reg,job,acceptance,sources[job["seed"]],run=True,
                    macro_checkpoint=_checkpoint_for(checkpoints,job),authorize=job["native_calls"],
                    surrogate=surrogates.get(job["seed"]) if job["arm"]=="surrogate_init_search" else None)
                result=replay(job)
                if result["original_native_calls"]!=sum(map(len,rows.values())):raise ValueError("Warm phase replay budget differs")
            receipts.append(result)
    return {"schema":SCHEMA,"status":"AUDITED_PHASE_COMPLETE","phase":phase,"authorized_new_native_calls":total,
            "reused_complete_job_count":len(complete),"jobs":receipts,"automatic_partial_retry":False}


def phase_inventory(saved,root):
    root,_,reg=_registration(saved,root)
    rows=[*(_status_row(root,j,training=True) for j in reg["macro_training_jobs"]),
          *(_status_row(root,j,training=False) for j in reg["jobs"])]
    def phase(training):
        ids={j["id"] for j in (reg["macro_training_jobs"] if training else reg["jobs"])}
        cohort=[r for r in rows if r["id"] in ids]
        blocked=[r["id"] for r in cohort if r["status"] not in ("FRESH","COMPLETE_INVENTORY_REQUIRES_AUDIT")]
        return {"registered_native_calls":sum(r["native_calls"] for r in cohort),
                "fresh_phase_native_calls":None if blocked else sum(r["native_calls"] for r in cohort if r["status"]=="FRESH"),
                "requires_explicit_individual_recovery":blocked,
                "complete_inventory_job_count":sum(r["status"]=="COMPLETE_INVENTORY_REQUIRES_AUDIT" for r in cohort),
                "native_readiness_not_proven":True}
    return {"registration":reg,"jobs":rows,"phases":{"train":phase(True),"evaluate":phase(False)},
            "native_calls_by_status":0,"inventory_is_not_independent_audit":True}


def capacity(saved,root,*,smoke_root):
    """Read-only prospective projection from complete audited warm smoke."""
    from ..evaluation.hardware_capacity import cohort_projection, prospective_remaining
    root,tasks,reg=_registration(saved,root)
    if saved["options"]["profile"]!="full":raise ValueError("Capacity projects the full warm study")
    measurements={}
    smoke=_warm_smoke(saved,tasks,root,smoke_root,measurements=measurements)
    cohorts={"macro_training":reg["macro_training_jobs"],"evaluation":reg["jobs"]}
    inventories={name:prospective_remaining([_status_row(root,j,training=name=="macro_training") for j in jobs])
                 for name,jobs in cohorts.items()}
    budgets={name:row["remaining_calls_upper_bound_if_original_inventory_audits"] for name,row in inventories.items()}
    location=root
    while not location.exists():location=location.parent
    projection=cohort_projection(measurements,budgets,free_bytes=shutil.disk_usage(location).free,tool="vitis_hls")
    return {"schema":SCHEMA,"status":"AUDITED_SMOKE_CAPACITY_ESTIMATE","smoke":smoke,
            "full_registered_maximum":reg["max_native_calls"],"remaining_inventory":inventories,"projection":projection,
            "native_launches_authorized":False,"includes_only_warm_study":True}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan-file",required=True);p.add_argument("--root",required=True)
    modes=p.add_mutually_exclusive_group(required=True);modes.add_argument("--status",action="store_true");modes.add_argument("--capacity",action="store_true");modes.add_argument("--run-job");modes.add_argument("--run-macro-training");modes.add_argument("--run-phase",choices=("train","evaluate"));modes.add_argument("--report")
    p.add_argument("--authorize-calls",type=int);p.add_argument("--smoke-root");p.add_argument("--resume",action="store_true");p.add_argument("--stop-after-episodes",type=int);p.add_argument("--stop-after-tasks",type=int);a=p.parse_args(argv)
    try:
        saved=_json(a.plan_file)
        if (a.resume and not (a.run_macro_training or a.run_job)) or (a.stop_after_episodes is not None and not a.run_macro_training) or (a.stop_after_tasks is not None and not a.run_job):
            raise ValueError("Resume and segment options must match original training/evaluation job")
        if a.run_macro_training:
            if a.authorize_calls is None:raise ValueError("Explicit macro native authorization required")
            result=run_macro_training(saved,a.root,a.run_macro_training,a.authorize_calls,smoke_root=a.smoke_root,resume=a.resume,segment=a.stop_after_episodes)
        elif a.run_job:result=run_job(saved,a.root,a.run_job,a.authorize_calls,smoke_root=a.smoke_root,resume=a.resume,segment=a.stop_after_tasks)
        elif a.run_phase:result=run_phase(saved,a.root,a.run_phase,a.authorize_calls,smoke_root=a.smoke_root)
        else:
            if a.authorize_calls is not None:raise ValueError("Status/report authorizes zero vendor calls")
            if a.report:result=report(saved,a.root,a.report,smoke_root=a.smoke_root)
            elif a.capacity:result=capacity(saved,a.root,smoke_root=a.smoke_root)
            else:
                result=phase_inventory(saved,a.root)
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as e:
        print(f"Warm-start study stopped: {e}",file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
