"""Prospective matched warm-start protocol and source-only proposal mechanics."""
from dataclasses import asdict, replace
import numpy as np
from ..clock_actions import normalize_clock_period_ns

ARMS=("cold_search","untrained_init_search","trained_init_search","trained_init_policy","macro_trained_init_search")
MAX_INITIAL_EDITS=32
MAX_PROPOSALS=64


def warm_start_contract(*, profile, clock_regime, reward_mode, seeds, tasks, calls):
    enabled=profile in ("full","smoke") and clock_regime=="search" and reward_mode=="dense_latency"
    split="validation" if profile=="smoke" else "test"
    ids=sorted(t.id for t in tasks if t.split==split and t.trained_mnist_directory is None) if enabled else []
    jobs=[{"id":f"s{s}_{arm}","seed":s,"arm":arm,"task_ids":ids,
           "native_calls":len(ids)*calls} for s in seeds for arm in ARMS] if enabled else []
    train=sorted(t.id for t in tasks if t.split=="train") if enabled else []
    train_jobs=[]
    for seed in seeds if enabled else ():
        rng=np.random.default_rng(seed)
        schedule=[train[int(i)] for _ in range(calls) for i in rng.permutation(len(train))]
        train_jobs.append({"id":f"s{seed}_macro_train","seed":seed,"schedule":schedule,"native_calls":len(schedule)})
    training=sum(j["native_calls"] for j in train_jobs)
    evaluation=sum(j["native_calls"] for j in jobs)
    return {"enabled":enabled,"arms":list(ARMS),"split":split,"base_catalog_only":True,
            "macro_training_jobs":train_jobs,"macro_training_native_calls":training,"evaluation_native_calls":evaluation,
            "macro_training_reward":"one_dense_latency_reward_per_complete_sampled_architecture",
            "macro_training_checkpoint_selection":"final_only_no_test_updates",
            "requires_separate_warm_smoke":enabled and profile=="full",
            "source_initializer_edits":"min(32,max(4,2*compute_operator_count))",
            "initializer_architecture_edits_only_with_joint_clock":True,
            "initializer_native_feedback":False,"initializer_policy_updates":False,
            "refinement":"incumbent_coordinate_random_same_seed_and_rule",
            "first_candidate_counts_as_native_call":True,"calls_per_task":calls,
            "jobs":jobs,"max_native_calls":training+evaluation,
            "existing_incremental_ppo_separate":True,"global_optimum_claimed":False}


def _entry(env, action, state, rank):
    idx,clock=int(action[0]),float(action[1])
    offer=env.offers[idx]
    return {"before_state_sha256":env.current.state_sha256,"action_index":idx,
            "source_action":asdict(offer) if offer is not None else None,
            "clock_ns":clock,"after_state_sha256":state.state_sha256,"proposal_rank":rank}


def _novel(env, proposals, seen, *, architecture_only=False):
    for rank, action in enumerate(proposals,1):
        if rank>MAX_PROPOSALS:break
        if architecture_only and int(action[0])==0:continue
        try:state=env.preview_action(action)
        except ValueError as exc:
            if not str(exc).startswith(("No-op architecture-clock","Repeated complete hardware state")):
                raise
            continue
        if state.state_sha256 in seen:continue
        return state,_entry(env,action,state,rank)
    return None


def source_initialize(env, agent, observation, *, edits):
    """No step(), vendor call, reward or policy update during initialization.

    Source-only temporary visits are separate from synthesized-state visits.
    Stop honestly on an exhausted greedy menu; never fabricate a candidate.
    """
    if type(edits) is not int or not 1<=edits<=MAX_INITIAL_EDITS:
        raise ValueError("Invalid source-only initialization depth")
    if env.calls or env.history or env.last_audit is not None or env.visited:
        raise ValueError("Initializer requires fresh source-only observation")
    seen={env.current.state_sha256}; trace=[]
    for _ in range(edits):
        next_pair=_novel(env,agent.ranked_frozen_actions(observation),seen,architecture_only=True)
        if next_pair is None:break
        state,row=next_pair
        trace.append(row);seen.add(state.state_sha256)
        env.current=state
        observation=env._observation()
    if env.calls or env.history or env.last_audit is not None or env.visited:
        raise RuntimeError("Source initializer unexpectedly altered native feedback")
    return env.current,trace


def coordinate_refinement(env, observation, rng):
    """Same bounded search rule for all classical arms; no trained weights."""
    allowed=np.flatnonzero(observation["action_mask"])
    if not len(allowed):raise ValueError("No source-legal refinement action")
    low,high=map(float,observation["clock_bounds_ns"])
    def proposals():
        for _ in range(MAX_PROPOSALS):
            idx=int(rng.choice(allowed))
            if rng.random()<.25:
                clock=rng.uniform(low,high)
            else:
                clock=env.current.clock_ns*rng.choice([.8,.9,1.,1.1,1.25])
            yield idx,normalize_clock_period_ns(float(np.clip(clock,low,high)),decimals=2)
    result=_novel(env,proposals(),env.visited)
    if result is None:raise RuntimeError("Refinement exhausted bounded source proposals; no native retry")
    return result


def frozen_refinement(env, observation, agent):
    result=_novel(env,agent.ranked_frozen_actions(observation),env.visited)
    if result is None:raise RuntimeError("Frozen policy exhausted source proposals; no native retry")
    return result


def sampled_source_initialize(env, agent, observation, *, edits):
    """Sample a complete source-only macro-action for terminal native PPO.

    Retain the joint likelihood of every original draw (including rejected
    clock-only, repeated and no-op draws). Never provide an intermediate
    synthetic reward, and never retry a failed macro under hidden seeds.
    The returned final tape uses the pre-macro value baseline.
    """
    if type(edits) is not int or not 1<=edits<=MAX_INITIAL_EDITS:
        raise ValueError("Invalid sampled initialization depth")
    if env.calls or env.history or env.last_audit is not None or env.visited:
        raise ValueError("Sampled macro requires fresh source-only observation")
    seen={env.current.state_sha256}; draws=[]; tapes=[]
    for edit in range(edits):
        accepted=False
        for rank in range(1,MAX_PROPOSALS+1):
            action,tape=agent.choose(observation,training=True,sample=True)
            if tape is None or tape.source_action_index!=int(action[0]):
                raise ValueError("Macro requires the original sampled policy tape")
            if tape.rejected_proposal_tapes or tape.source_macro_prefix_tapes:
                raise ValueError("Macro cannot contain nested proposal tapes")
            tapes.append(tape)
            raw=tape.sampled_clock_fraction
            row={"edit":edit,"proposal_rank":rank,"action_index":int(action[0]),
                 "clock_ns":float(action[1]),"clock_latent":float(raw.item()) if raw is not None else None,
                 "before_state_sha256":env.current.state_sha256,
                 "source_action":asdict(env.offers[int(action[0])]) if env.offers[int(action[0])] is not None else None}
            state=None;reason=None
            if int(action[0])==0:
                reason="clock_only_not_initializer_edit"
            else:
                try:state=env.preview_action(action)
                except ValueError as exc:
                    if not str(exc).startswith(("No-op architecture-clock","Repeated complete hardware state")):
                        raise
                    reason="non_novel_source_proposal"
                if state is not None and state.state_sha256 in seen:
                    state=None;reason="source_only_visited"
            row.update({"accepted":state is not None,"rejection_reason":reason,
                        "after_state_sha256":state.state_sha256 if state is not None else None})
            draws.append(row)
            if state is None:continue
            seen.add(state.state_sha256);env.current=state;observation=env._observation()
            accepted=True;break
        if not accepted:
            raise RuntimeError("Sampled macro exhausted source proposals; no native evaluation or update authorized")
    if env.calls or env.history or env.last_audit is not None or env.visited:
        raise RuntimeError("Sampled macro unexpectedly consumed native feedback")
    final=tapes[-1]
    macro=replace(final,log_probability=sum((x.log_probability for x in tapes)),
                  entropy=sum((x.entropy for x in tapes)),value=tapes[0].value,
                  source_macro_prefix_tapes=tuple(tapes[:-1]))
    return env.current,draws,macro
