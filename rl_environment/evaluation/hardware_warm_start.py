"""Prospective matched warm-start protocol and source-only proposal mechanics."""
from dataclasses import asdict, replace
import numpy as np
from ..clock_actions import normalize_clock_period_ns
from .hardware_clock_refinement import clock_candidates, is_clock_slot
from .hardware_initializer_termination import stop_state, termination_summary

ARMS=("cold_search","untrained_init_search","trained_init_search","trained_init_policy","macro_trained_init_search",
      "cold_bottleneck","untrained_init_bottleneck","macro_trained_init_bottleneck",
      "random_pool_init_search","surrogate_init_search",
      "macro_no_message_passing_search","macro_no_contract_features_search")
MACRO_VARIANTS=("full","no_message_passing","no_contract_features")
MACRO_ABLATION_ARMS={"macro_no_message_passing_search":"no_message_passing",
                     "macro_no_contract_features_search":"no_contract_features"}
POOL_ARMS=frozenset(("random_pool_init_search","surrogate_init_search"))
COLD_ARMS=frozenset(("cold_search","cold_bottleneck"))
MACRO_ARMS=frozenset(("macro_trained_init_search","macro_trained_init_bottleneck",*MACRO_ABLATION_ARMS))
BOTTLENECK_ARMS=frozenset(("cold_bottleneck","untrained_init_bottleneck","macro_trained_init_bottleneck"))
MAX_INITIAL_EDITS=32
MAX_PROPOSALS=64


def macro_variant_for_arm(arm):
    return MACRO_ABLATION_ARMS.get(arm,"full")


def macro_representation(plan,variant):
    """Same policy parameterization; disable exactly one representation channel."""
    if variant not in MACRO_VARIANTS:raise ValueError("Unknown macro representation variant")
    if not all(plan[k] is True for k in ("message_passing","trial_history","contract_features")):
        raise ValueError("Macro variants require a full-feature source policy specification")
    return {"message_passing":variant!="no_message_passing","use_trial_history":True,
            "use_contract_features":variant!="no_contract_features"}


def warm_start_contract(*, profile, clock_regime, reward_mode, seeds, tasks, calls):
    enabled=profile in ("full","smoke") and clock_regime=="search" and reward_mode=="dense_latency"
    split="validation" if profile=="smoke" else "test"
    primary=sorted(t.id for t in tasks if t.split==split and t.trained_mnist_directory is None) if enabled else []
    applications=sorted(t.id for t in tasks if t.split==split and t.trained_mnist_directory is not None) if enabled and profile=="full" else []
    ids=primary+applications
    long_calls=calls*(3 if profile=="full" else 2)
    if enabled and not 1<=calls<=long_calls<=100:
        raise ValueError("Invalid warm-start native budget")
    jobs=[{"id":f"s{s}_{arm}","seed":s,"arm":arm,"task_ids":ids,
           "calls_per_task":long_calls if arm in COLD_ARMS else calls,
           "native_calls":len(ids)*(long_calls if arm in COLD_ARMS else calls)}
          for s in seeds for arm in ARMS] if enabled else []
    if enabled and any(t.split=="train" and t.trained_mnist_directory is not None for t in tasks):
        raise ValueError("Trained application graph cannot enter macro training")
    train=sorted(t.id for t in tasks if t.split=="train") if enabled else []
    train_jobs=[]
    for seed in seeds if enabled else ():
        rng=np.random.default_rng(seed)
        schedule=[train[int(i)] for _ in range(calls) for i in rng.permutation(len(train))]
        for variant in MACRO_VARIANTS:
            suffix="" if variant=="full" else "_"+variant
            train_jobs.append({"id":f"s{seed}_macro_train{suffix}","seed":seed,"representation_variant":variant,
                               "schedule":list(schedule),"native_calls":len(schedule)})
    training=sum(j["native_calls"] for j in train_jobs)
    evaluation=sum(j["native_calls"] for j in jobs)
    return {"enabled":enabled,"arms":list(ARMS),"split":split,"primary_base_catalog_only":True,
            "primary_task_ids":primary,"secondary_application_task_ids":applications,
            "application_native_calls":sum(len(applications)*j["calls_per_task"] for j in jobs),
            "application_native_classification_accuracy_measured":False,
            "macro_training_jobs":train_jobs,"macro_training_native_calls":training,"evaluation_native_calls":evaluation,
            "macro_training_reward":"one_dense_latency_reward_per_complete_sampled_architecture",
            "macro_training_checkpoint_selection":"final_only_no_test_updates",
            "macro_representation_ablations":{"variants":list(MACRO_VARIANTS),"matched_training_graph_order_seed_native_budget":True,
                "secondary_contrasts":[["macro_no_message_passing_search","macro_trained_init_search"],["macro_no_contract_features_search","macro_trained_init_search"]],
                "same_coordinate_refinement":True,"history_ablation_not_informative_before_first_native_feedback":True},
            "requires_separate_warm_smoke":enabled and profile=="full",
            "source_initializer_edits":"maximum_min(32,max(4,2*compute_operator_count))",
            "source_initializer_termination":{"action_zero":"stop_with_conditional_clock_in_initializer_only",
                "zero_architecture_edits_permitted":True,"sampled_stop_in_joint_likelihood":True,
                "same_clock_stop_is_legal":True,"random_pool_uses_fixed_upper_horizon":True,
                "ordinary_native_action_zero_remains_clock_only":True},
            "initializer_architecture_edits_only_with_joint_clock":True,
            "initializer_native_feedback":False,"initializer_policy_updates":False,
            "refinement":"incumbent_coordinate_random_or_audited_bottleneck_same_seed_and_rule",
            "adaptive_clock_refinement":{"native_trial_indices":"1+3k_zero_based","same_architecture_requests":True,
                "radius_initial_fraction":.15,"minimum_radius_ns":.01,"uses_original_timing_pressure":True,
                "uses_only_original_periods_same_architecture":True,"fallback_to_original_search":True,
                "additional_native_calls":0,"monotonic_feasibility_assumed":False,"global_optimum_claimed":False},
            "extended_cold_calls_per_task":long_calls,"equal_budget_cold_prefix":calls,
            "extended_reference_is_offline_not_global_optimum":True,
            "primary_hybrid_contrasts":[["cold_search","macro_trained_init_search"],["cold_bottleneck","macro_trained_init_bottleneck"]],
            "informed_control_is_not_external_AutoDSE":True,
            "supervised_control":{"training_labels":"same_seed_audited_macro_training_cases","additional_native_training_calls":0,
                "candidate_pool_size":8,"epochs":12,"batch_size":16,"hidden":64,
                "same_random_pool_control":True,"no_test_updates":True,"not_external_HARP_or_Active_CEM":True,
                "secondary_frozen_diagnostics":{"cohort":"first_original_random_and_ranked_pool_native_trials",
                    "metrics":["brier_score","conditional_log_latency_mae","five_fixed_calibration_bins","distinct_both_qualified_pairwise_concordance"],
                    "base_and_application_cohorts_separate":True,"no_unevaluated_labels":True,"native_calls":0}},
            "secondary_latency_decomposition":{"budgets":"first_and_equal_final","conditional_on_both_qualified":True,
                "all_registered_contrasts":True,"base_and_application_cohorts_separate":True,"descriptive_not_causal":True,"native_calls":0},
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


def source_initialize(env, agent, observation, *, edits, allow_stop=False):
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
        ranked=agent.ranked_frozen_actions(observation)
        if allow_stop:
            next_pair=None
            for rank,action in enumerate(ranked,1):
                if rank>MAX_PROPOSALS:break
                if int(action[0])==0:
                    state=stop_state(env,observation,action)
                    next_pair=(state,{**_entry(env,action,state,rank),"source_termination":True})
                    break
                pair=_novel(env,(action,),seen,architecture_only=True)
                if pair is not None:
                    state,row=pair
                    next_pair=(state,{**row,"proposal_rank":rank,"source_termination":False})
                    break
        else:
            next_pair=_novel(env,ranked,seen,architecture_only=True)
        if next_pair is None:break
        state,row=next_pair
        trace.append(row);seen.add(state.state_sha256)
        env.current=state
        if row.get("source_termination"):break
        observation=env._observation()
    if env.calls or env.history or env.last_audit is not None or env.visited:
        raise RuntimeError("Source initializer unexpectedly altered native feedback")
    return env.current,trace


def random_source_pool(env,*,edits,seed,pool_size=8):
    """Generate bounded complete candidate states without HLS or policy weights."""
    if type(edits) is not int or not 1<=edits<=MAX_INITIAL_EDITS or type(pool_size) is not int or not 1<=pool_size<=8:
        raise ValueError("Invalid source pool bounds")
    if env.calls or env.history or env.last_audit is not None or env.visited:
        raise ValueError("Source pool requires fresh source-only observation")
    from .hardware_qor_surrogate import snapshot
    rng=np.random.default_rng(seed);pool=[]
    for _ in range(pool_size):
        env.current=env.initial;obs=env._observation()
        seen={env.current.state_sha256};trace=[]
        for _ in range(edits):
            allowed=np.flatnonzero(obs["action_mask"]);allowed=allowed[allowed!=0]
            if not len(allowed):break
            low,high=map(float,obs["clock_bounds_ns"])
            proposals=((int(rng.choice(allowed)),normalize_clock_period_ns(float(rng.uniform(low,high)),decimals=2))
                       for _ in range(MAX_PROPOSALS))
            pair=_novel(env,proposals,seen,architecture_only=True)
            if pair is None:break
            state,row=pair;trace.append(row);seen.add(state.state_sha256)
            env.current=state;obs=env._observation()
        pool.append((env.current,trace,snapshot(obs)))
    if env.calls or env.history or env.last_audit is not None or env.visited:
        raise RuntimeError("Source pool consumed native feedback")
    return pool


def architecture_key(state):
    """Identity of complete source requests excluding the requested clock."""
    return replace(state,clock_ns=10.).state_sha256


def adaptive_clock_refinement(env, observation, rows):
    """Use one ordinary native slot, or return None for original search."""
    if not is_clock_slot(len(rows)) or not observation["action_mask"][0]:
        return None
    key=architecture_key(env.current)
    previous=[r for r in rows if r["architecture_without_clock_sha256"]==key]
    incumbent=next((r for r in previous if r["state_sha256"]==env.current.state_sha256),None)
    if incumbent is None or env.last_audit is None or env.last_audit["state_sha256"]!=env.current.state_sha256:
        raise ValueError("Clock refinement must use an audited incumbent")
    timing=env.last_audit["hls_timing"]["hls_timing_feasible"]
    if type(timing) is not bool:raise ValueError("Missing audited HLS clock feasibility")
    low,high=map(float,observation["clock_bounds_ns"])
    prior_periods=[r["requested_clock_ns"] for r in previous]
    proposals=clock_candidates(env.current.clock_ns,prior_periods,prefer_slower=not timing,low=low,high=high)
    result=_novel(env,((0,p) for p in proposals),env.visited)
    if result is None:return None
    state,row=result
    if architecture_key(state)!=key:raise ValueError("Clock-only probe changed architecture requests")
    return state,{**row,"refinement_kind":"adaptive_clock_only","clock_refinement":{
        "architecture_without_clock_sha256":key,"original_periods_ns":prior_periods,
        "incumbent_hls_timing_feasible":timing,"ordered_candidate_periods_ns":proposals,
        "monotonic_feasibility_assumed":False}}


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


def bottleneck_refinement(env, observation, rng):
    """Audited whole-top pressure heuristic, not AutoDSE reproduction.

    Use the same candidate pool, exploration and tie rule for every initializer.
    Score only compiler-legal actions using the matching incumbent audit.
    """
    from ..agents.hardware_bottleneck import bottleneck_scores
    if env.last_audit is None:
        raise ValueError("Bottleneck refinement requires original incumbent audit")
    if env.last_audit.get("state_sha256")!=env.current.state_sha256:
        raise ValueError("Bottleneck audit does not match refinement base")
    allowed=np.flatnonzero(observation["action_mask"])
    if not len(allowed):raise ValueError("No source-legal refinement action")
    low,high=map(float,observation["clock_bounds_ns"])
    pool=[]
    for _ in range(MAX_PROPOSALS):
        idx=int(rng.choice(allowed))
        if rng.random()<.25:clock=rng.uniform(low,high)
        else:clock=env.current.clock_ns*rng.choice([.8,.9,1.,1.1,1.25])
        action=(idx,normalize_clock_period_ns(float(np.clip(clock,low,high)),decimals=2))
        if action not in pool:pool.append(action)
    # A full random permutation breaks score ties reproducibly and retains
    # exploration even when the heuristic has systematic bias.
    order=rng.permutation(len(pool)).tolist()
    if rng.random()>=.25:
        scores=bottleneck_scores(observation,pool,env.last_audit)
        order.sort(key=lambda i:-float(scores[i]))
    result=_novel(env,(pool[i] for i in order),env.visited)
    if result is None:raise RuntimeError("Bottleneck refinement exhausted source proposals; no native retry")
    return result


def frozen_refinement(env, observation, agent):
    result=_novel(env,agent.ranked_frozen_actions(observation),env.visited)
    if result is None:raise RuntimeError("Frozen policy exhausted source proposals; no native retry")
    return result


def sampled_source_initialize(env, agent, observation, *, edits, allow_stop=False):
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
            state=None;reason=None;terminal=False
            if int(action[0])==0 and allow_stop:
                state=stop_state(env,observation,action);terminal=True
            elif int(action[0])==0:
                reason="clock_only_not_initializer_edit"
            else:
                try:state=env.preview_action(action)
                except ValueError as exc:
                    if not str(exc).startswith(("No-op architecture-clock","Repeated complete hardware state")):
                        raise
                    reason="non_novel_source_proposal"
                if state is not None and state.state_sha256 in seen:
                    state=None;reason="source_only_visited"
            row.update({"accepted":state is not None,"rejection_reason":reason,"source_termination":terminal,
                        "after_state_sha256":state.state_sha256 if state is not None else None})
            draws.append(row)
            if state is None:continue
            seen.add(state.state_sha256);env.current=state;observation=env._observation()
            accepted=True;break
        if not accepted:
            raise RuntimeError("Sampled macro exhausted source proposals; no native evaluation or update authorized")
        if terminal:break
    if env.calls or env.history or env.last_audit is not None or env.visited:
        raise RuntimeError("Sampled macro unexpectedly consumed native feedback")
    if allow_stop:termination_summary(draws,edits,require_complete=True)
    final=tapes[-1]
    macro=replace(final,log_probability=sum((x.log_probability for x in tapes)),
                  entropy=sum((x.entropy for x in tapes)),value=tapes[0].value,
                  source_macro_prefix_tapes=tuple(tapes[:-1]))
    return env.current,draws,macro
