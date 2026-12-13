"""Dedicated PPO terminal-reward source macro training; no test tasks enter updates."""
from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from .hardware_campaign import _environment, _policy_digest, _runtime_identity, _regular_file, _write_json_new
from .hardware_experiment import _case_tool_identity, _check_full_launch
from ..agents.hardware_algorithms import create_hardware_method
from ..agents.hardware_agent import torch
from ..environments.hardware_gym import _validated_native_result
from ..environments.hardware_space import COMPUTE_KINDS
from ..infrastructure.hardware_native import execute_native_case, audit_native_case, planned_case
from ..evaluation.hardware_warm_start import sampled_source_initialize
from ..reward import hardware_trial_reward
from .hardware_regimes import onnx_structure_sha256

SCHEMA="fpgai-research/rl-terminal-macro-training/v1"


def _canonical(value):
    return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))


def _digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _json(path):
    return json.loads(_regular_file(Path(path)).read_text())


def _agent(source_job,seed,variant="full"):
    from ..evaluation.hardware_warm_start import macro_representation
    p=source_job["plan"]
    return create_hardware_method("ppo",seed=seed,hidden=p["hidden"],ppo_epochs=p["ppo_epochs"],ppo_clip=p["ppo_clip"],
        **macro_representation(p,variant))


def _episode(saved,job,index,task,agent,dest,acceptance,*,run,collector=None,diagnostics=None):
    if task.split!="train":raise ValueError("Heldout task cannot enter macro training")
    if dest.is_symlink():raise ValueError("Unsafe macro training episode")
    opts=saved["options"]
    env=_environment(task,root=dest/"source_only",calls_per_episode=1,native=False,
        vitis=opts["vitis"],timeout=opts["timeout"],clock_regime="search",
        reward_mode=opts["reward_mode"],reward_reference_ns=opts["reward_reference_ns"])
    try:
        # Seed the complete stochastic source trajectory independently each episode.
        seed=int.from_bytes(sha256(f"{job['seed']}:macro:{index}".encode()).digest()[:8],"big")
        torch.manual_seed(seed)
        obs,_=env.reset(seed=seed)
        before=_policy_digest(agent)
        depth=min(32,max(4,2*sum(op.kind in COMPUTE_KINDS for op in env.initial.model.operators)))
        from ..evaluation.hardware_initializer_termination import termination_summary
        state,trace,tape=sampled_source_initialize(env,agent,obs,edits=depth,allow_stop=True)
        source_snapshot=None
        if collector is not None:
            if run:raise ValueError("Supervised corpus collection requires read-only replay")
            from ..evaluation.hardware_qor_surrogate import snapshot
            source_snapshot=snapshot(env._observation())
        initial=_canonical({"schema":SCHEMA,"episode":index,"task_id":task.id,"seed":seed,
            "policy_before_sha256":before,"initial_state_sha256":env.initial.state_sha256,
            "candidate_state_sha256":state.state_sha256,"requested_clock_ns":state.clock_ns,
            "requests":[asdict(x) for x in state.requests],"sampled_source_trace":trace,
            "native_calls_before_candidate":0,"max_source_edits":depth,
            "initializer_termination":termination_summary(trace,depth,require_complete=True)})
        if run:
            dest.mkdir(parents=True,exist_ok=False)
            _write_json_new(dest/"initialization.json",initial)
        elif _json(dest/"initialization.json")!=initial:
            raise ValueError("Original sampled macro trajectory does not replay")
        case=dest/"case"
        plan=planned_case(state,env.samples)
        if run:first=execute_native_case(case,state,env.samples,vitis=opts["vitis"],timeout_seconds=opts["timeout"])
        audit=audit_native_case(case,state,env.samples)
        if run and first!=audit:raise ValueError("Macro original execution and audit disagree")
        _validated_native_result(audit,case=case,state=state,plan=plan)
        if _case_tool_identity([{"native_case":str(case)}])!=acceptance["tool_identity"]:
            raise ValueError("Macro training original tool differs from accepted smoke")
        latency=audit["hls_estimated_latency_ns"]
        reward=hardware_trial_reward(mode=env.reward_mode,previous_best_ns=None,updated_best_ns=latency,
            qualified=audit["qualified"],evaluated_latency_ns=latency,reference_ns=env.reward_reference_ns,
            evaluated_clock_ns=state.clock_ns)
        # Bind the one actual terminal result to the original live Gym state,
        # then use the existing hard-gated PPO observe() and independent replay.
        env.current=state;env.calls=1;env.last_audit=audit;env.visited.add(state.state_sha256)
        env.best_latency_ns=latency
        env.history.append({"action_index":tape.source_action_index,"clock_ns":state.clock_ns,
            "audit":audit,"reward":reward,"best_ns":latency})
        info={"schema":"fpgai-research/rl-hardware-gym-native/v1","state_sha256":state.state_sha256,
              "native_case":str(case),"native_vitis_calls":1,"qualified":audit["qualified"],"original_vitis_audit":audit}
        agent.observe(tape,reward,info=info,env=env)
        gradient=agent.finish_episode(complete=True)
        record=_canonical({"schema":SCHEMA,"episode":index,"task_id":task.id,"native_case":str(case),
            "native_audit":audit,"reward":reward,"gradient":gradient,"policy_after_sha256":_policy_digest(agent),
            "original_native_calls":1})
        if run:_write_json_new(dest/"trial.json",record)
        elif _json(dest/"trial.json")!=record:raise ValueError("Macro original gradient/receipt does not replay")
        if set(x.name for x in dest.iterdir())!={"initialization.json","case","trial.json"}:
            raise ValueError("Unexpected macro episode inventory")
        if collector is not None:
            from ..evaluation.hardware_qor_surrogate import audited_sample
            collector.append(audited_sample(task,state,source_snapshot,audit))
        if diagnostics is not None:
            if run:raise ValueError("Diagnostics require original read-only replay")
            from ..evaluation.hardware_macro_diagnostics import episode_diagnostic
            diagnostics.append(episode_diagnostic(job,initial,record))
        return record
    finally:env.close()


def _checkpoint_provenance(saved,tasks,job,source_job,initial):
    p=source_job["plan"]
    trained=set(job["schedule"])
    # Record only actually exposed training graphs, not every available train graph.
    provenance_tasks=[t for t in tasks if t.split!="train" or t.id in trained]
    return {"campaign_source_sha":saved["source_revision_sha"],"algorithm":"ppo",
            "episode":len(job["schedule"])-1,"task_id":job["schedule"][-1],
            "task_manifest_provenance":[t.metadata() for t in provenance_tasks],
            "training_graph_sha256_by_task":{t.id:onnx_structure_sha256(t.onnx) for t in provenance_tasks if t.split=="train"},
            "actual_training_task_ids":sorted(trained),"training_source_family":job.get("source_family"),
            "initial_policy_sha256":initial,"runtime_identity":_runtime_identity(),
            "learning_mode":"terminal_reward_source_macro","representation_variant":job.get("representation_variant","full"),"reward_mode":p["reward_mode"],
            "reward_reference_ns":p["reward_reference_ns"],"network_regime":"family" if "source_family" in job else p["network_regime"],
            "clock_regime":"search","fixed_clock_ns":None,"registered_macro_job_sha256":_digest(job)}


def _prefix(dest,total):
    from .hardware_warm_recovery import macro_inventory
    return macro_inventory(dest,total)["completed_native_call_inventory"]


def _process(saved,tasks,job,source_job,dest,acceptance,*,authorize=None,resume=False,segment=None,collector=None,diagnostics=None):
    """Replay all completed episodes, then optionally append exact new calls."""
    if collector is not None and (authorize is not None or collector):
        raise ValueError("Supervised corpus must start empty and collect only complete read-only audit")
    collected=[] if collector is not None else None
    if diagnostics is not None and (authorize is not None or diagnostics):
        raise ValueError("Diagnostics collector must start empty and collect complete read-only audit")
    diagnostic_rows=[] if diagnostics is not None else None
    total=job["native_calls"]
    if total!=len(job["schedule"]) or not total:raise ValueError("Invalid macro training budget")
    by_task={t.id:t for t in tasks}
    if "source_family" in job:
        from ..evaluation.hardware_family_transfer import verify_family_job
        verify_family_job(saved["registered_family_transfer"],job,saved["operator_family_by_task"],training=True)
    if any(by_task[x].split!="train" for x in job["schedule"]):
        raise ValueError("Macro schedule contains a heldout graph")
    # Keep read-only audits from changing caller RNG state.
    with torch.random.fork_rng(devices=[]):
        variant=job.get("representation_variant","full")
        agent=_agent(source_job,job["seed"],variant);initial=_policy_digest(agent)
        meta=_canonical({"schema":SCHEMA,"plan_sha256":_digest(saved),"job":job,"runtime":_runtime_identity(),
                        "initial_policy_sha256":initial,"exact_optimizer_replay_on_resume":True,
                        "reward_mode":saved["options"]["reward_mode"],
                        "reward_reference_ns":saved["options"]["reward_reference_ns"],
                        "policy_update_schedule":"complete_terminal_reward_episode_only"})
        if authorize is None or resume:
            if _json(dest/"job.json")!=meta:raise ValueError("Original macro job metadata changed")
            start=_prefix(dest,total)
        else:
            if dest.exists() or dest.is_symlink():raise FileExistsError("Original macro training already exists")
            start=0
        if authorize is None:
            if start!=total:raise ValueError("Macro training not independently complete")
            stop=start
        else:
            if type(authorize) is not int or authorize<0:raise ValueError("Exact nonnegative macro native authorization required")
            if authorize==0 and not (resume and start==total and not (dest/"checkpoint").exists()):
                raise ValueError("Zero calls allowed only for recovery of missing final checkpoint")
            if segment is not None and (type(segment) is not int or segment<1):raise ValueError("Positive completed-episode segment required")
            stop=min(total,start+(segment if segment is not None else total))
            if authorize!=stop-start:raise ValueError("Authorized macro calls differ from remaining segment")
            if authorize:_check_full_launch(acceptance,vitis=saved["options"]["vitis"],root=dest,calls=authorize)
        # Reconstruct the optimizer and policy exactly from immutable original
        # source trajectories, native audits and gradient records; no vendor calls.
        for i in range(start):
            _episode(saved,job,i,by_task[job["schedule"][i]],agent,dest/f"episode_{i:06d}",acceptance,run=False,collector=collected,diagnostics=diagnostic_rows)
        if authorize is not None:
            if not resume:
                dest.mkdir(parents=True,exist_ok=False);_write_json_new(dest/"job.json",meta)
            for i in range(start,stop):
                row=_episode(saved,job,i,by_task[job["schedule"][i]],agent,dest/f"episode_{i:06d}",acceptance,run=True)
                print(json.dumps({"event":"macro_training_episode","macro_training_job":job["id"],
                    "seed":job["seed"],"task_id":row["task_id"],"completed":i+1,"total":total,
                    "reward_mode":meta["reward_mode"],"reward_reference_ns":meta["reward_reference_ns"],
                    "episode_return":row["reward"],"qualified":row["native_audit"]["qualified"],
                    "gradient_receipt":row["gradient"]},allow_nan=False),flush=True,file=__import__("sys").stderr)
        if stop<total:
            return {"status":"PAUSED_AT_COMPLETED_EPISODE_BOUNDARY","job":job["id"],"completed":stop,"remaining":total-stop}
        checkpoint=dest/"checkpoint";provenance=_checkpoint_provenance(saved,tasks,job,source_job,initial)
        final=_policy_digest(agent)
        if authorize is not None:
            from .hardware_warm_recovery import atomic_checkpoint
            atomic_checkpoint(agent,checkpoint,provenance)
        frozen=_agent(source_job,job["seed"],variant)
        manifest=frozen.load_private(checkpoint,load_optimizer=False)
        if (any(manifest.get(k)!=v for k,v in provenance.items()) or _policy_digest(frozen)!=final
                or manifest["online_updates"]!=agent.updates or agent.updates!=total*agent.ppo_epochs):
            raise ValueError("Final macro checkpoint differs from exact audited optimizer replay")
        if diagnostic_rows is not None and len(diagnostic_rows)!=total:raise ValueError("Incomplete audited macro diagnostics")
        if collector is not None:
            if len(collected)!=total:raise ValueError("Incomplete audited supervised corpus")
            collector.extend(collected)
        if diagnostics is not None:diagnostics.extend(diagnostic_rows)
        return {"status":"AUDITED_COMPLETE","job":job["id"],"native_calls":total,
                "checkpoint":str(checkpoint),"policy_sha256":final,"native_calls_by_audit":0}


def train(saved,tasks,job,source_job,root,acceptance,authorize,*,resume=False,segment=None):
    result=_process(saved,tasks,job,source_job,root/job["id"],acceptance,
                    authorize=authorize,resume=resume,segment=segment)
    if result["status"]=="AUDITED_COMPLETE":
        replay=audit(saved,tasks,job,source_job,root,acceptance)
        if result!=replay:raise ValueError("Independent complete macro optimizer replay differs")
    return result


def audit(saved,tasks,job,source_job,root,acceptance,*,collector=None,diagnostics=None):
    return _process(saved,tasks,job,source_job,root/job["id"],acceptance,collector=collector,diagnostics=diagnostics)
