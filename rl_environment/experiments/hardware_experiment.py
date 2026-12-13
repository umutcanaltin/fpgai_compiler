"""Preregister matched hardware RL experiments and explicitly authorized foreground runs.

No scheduler, implicit native calls, proxy reward, or automatic resume.
Every job uses the canonical hardware_campaign runner and independent replay.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys

from .hardware_campaign import (
    campaign_plan, read_tasks, run_campaign, audit_campaign, source_preflight,
    _regular_file, _source_revision, _write_json_new, _read_jsonl,
)
from .hardware_warm_recovery import exclusive_job
from .hardware_regimes import onnx_structure_sha256, onnx_operator_family, onnx_topology_sha256
from ..agents.hardware_algorithms import BASELINE_METHODS, EXTENDED_BASELINES, NO_CHECKPOINT_METHODS
from ..evaluation.hardware_statistics import analysis_contract
from ..evaluation.hardware_followup_selection import followup_contract
from ..evaluation.hardware_hybrid_physical import hybrid_physical_contract
from ..evaluation.hardware_family_transfer import family_transfer_contract
from ..evaluation.hardware_search_efficiency import search_efficiency_contract
from ..evaluation.hardware_warm_start import warm_start_contract

SCHEMA = "fpgai-research/hardware-rl-experiment/v1"
LEARNED = ("actor_critic", "reinforce", "ppo")
CONTROLS = ("random", "local_adaptive", "bayes_linear", "untrained_gnn")


def build_plan(tasks, *, tasks_path, root, source_sha, profile, seeds,
               clock_regime, reward_mode, reward_reference_ns, ablations,
               vitis, timeout, extended_controls=False, smoke_plan_file=None,
               learning_curve=False, bottleneck_control=False, contract_ablation=False,
               long_training=False):
    if profile not in ("smoke", "full"):
        raise ValueError("Unknown experiment profile")
    if type(long_training) is not bool or (long_training and profile != "full"):
        raise ValueError("1000-episode training requires full profile")
    if type(contract_ablation) is not bool:
        raise ValueError("Explicit Boolean compiler contract ablation required")
    if type(bottleneck_control) is not bool:
        raise ValueError("Explicit Boolean informed-search control required")
    if type(learning_curve) is not bool or (learning_curve and profile != "full"):
        raise ValueError("Intermediate checkpoint learning curves require the full profile")
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s <= 2**31 for s in seeds)):
        raise ValueError("Unique explicit bounded seeds required")
    if profile == "full" and len(seeds) < 3:
        raise ValueError("Full protocol requires at least three independent seeds")
    if type(timeout) is not int or not 1 <= timeout <= 172800:
        raise ValueError("Native timeout outside allowed range")
    if clock_regime not in ("fixed", "search", "task_fixed"):
        raise ValueError("Unknown clock regime")
    splits = {name: [t for t in tasks if t.split == name]
              for name in ("train", "validation", "test")}
    if any(len(v) < 2 for v in splits.values()):
        raise ValueError("Every split needs at least two graph tasks")
    hashes = {}
    topologies = {}
    families = {}
    split_hashes = {k: set() for k in splits}
    for task in tasks:
        digest = onnx_structure_sha256(task.onnx)
        if digest in hashes:
            raise ValueError("Experiment requires unique graph structures, not merely different weights")
        hashes[digest] = task.id
        topologies[task.id] = onnx_topology_sha256(task.onnx)
        families[task.id] = onnx_operator_family(task.onnx)
        split_hashes[task.split].add(digest)
    application_tasks = {t.id: t.trained_mnist_kind for t in tasks if t.trained_mnist_directory is not None}
    if application_tasks and (profile != "full" or len([t for t in splits["test"] if t.id not in application_tasks]) < 10):
        raise ValueError("Trained supplement requires full profile and at least ten base test graphs")
    train_topologies = {topologies[t.id] for t in splits["train"]}
    heldout_strata = {t.id: ("seen_ordered_topology" if topologies[t.id] in train_topologies
                             else "unseen_ordered_topology")
                      for t in tasks if t.split != "train"}
    if profile == "smoke" and any(len(v) != 2 for v in splits.values()):
        raise ValueError("Smoke uses exactly two tasks per split; use the six-graph demo catalog")
    if profile == "full" and len(split_hashes["train"]) < 100:
        raise ValueError("Full protocol requires at least 100 distinct training graphs")
    if profile == "full" and any(len(split_hashes[k]) < 10 for k in ("validation", "test")):
        raise ValueError("Full protocol requires at least ten unique graphs in each heldout split")
    # Use every training graph at least once. Never describe repetitions as
    # independent graph generalization.
    train_episodes = 1000 if long_training else len(splits["train"])
    if train_episodes < len(splits["train"]):
        raise ValueError("Training schedule must cover every original training graph")
    # Extended acquisition controls need more than two calls to exercise
    # their adaptive selection after initial observations.
    calls = (4 if extended_controls else 2) if profile == "smoke" else 10
    smoke_path = (Path(smoke_plan_file).expanduser().absolute()
                  if smoke_plan_file is not None else None)
    if smoke_path is not None and profile != "full":
        raise ValueError("Only a full plan may reference a prior smoke plan")
    smoke_hash = (sha256(_regular_file(smoke_path).read_bytes()).hexdigest()
                  if smoke_path is not None else None)
    root = Path(root).expanduser().absolute()
    tasks_path = Path(tasks_path).expanduser().absolute()
    treatments = [(m, m, True, True) for m in LEARNED]
    if ablations:
        treatments.extend([("ppo_no_message_passing", "ppo", False, True),
                           ("ppo_no_trial_history", "ppo", True, False)])
    if contract_ablation:
        treatments.append(("ppo_no_contract_features", "ppo", True, True))
    control_methods = (*CONTROLS, *EXTENDED_BASELINES) if extended_controls else CONTROLS
    if bottleneck_control:
        control_methods = (*control_methods, "bottleneck_coordinate")
    controls = [(m, m, True, True) for m in control_methods]
    # Milestones fixed before native work; only final checkpoint enters test.
    milestones = ([train_episodes * numerator // 4 for numerator in (1, 2, 3)]
                  if learning_curve else [])
    jobs = []
    for seed in seeds:
        train_ids = {}
        for label, method, mp, history in treatments:
            ident = f"s{seed}_{label}_train"
            out = root / ident
            plan = campaign_plan(
                tasks=tasks, split="train", method=method, episodes=train_episodes,
                calls_per_episode=calls, total_authorized_calls=None, seed=seed,
                evaluation=False, checkpoint=None, hidden=64, ppo_epochs=3, ppo_clip=.2,
                message_passing=mp, use_trial_history=history,
                    use_contract_features=label != "ppo_no_contract_features",
                network_regime="cross_family", clock_regime=clock_regime,
                reward_mode=reward_mode, reward_reference_ns=reward_reference_ns,
            )
            train_ids[label] = ident
            jobs.append({"id": ident, "root": str(out), "requires": [],
                         "plan": plan, "stochastic_evaluation": False})
        validation_ids = []
        for split in (("validation",) if profile == "smoke" else ("validation", "test")):
            if split == "test":
                for count in milestones:
                    label = f"ppo_checkpoint_{count:04d}"
                    training_id = train_ids["ppo"]
                    ident = f"s{seed}_{label}_validation"
                    checkpoint = str(root / training_id / "checkpoints" / f"episode_{count-1:06d}")
                    plan = campaign_plan(
                        tasks=tasks, split="validation", method="ppo",
                        episodes=len(splits["validation"]), calls_per_episode=calls,
                        total_authorized_calls=None, seed=seed, evaluation=True,
                        checkpoint=checkpoint, hidden=64, ppo_epochs=3, ppo_clip=.2,
                        network_regime="cross_family", clock_regime=clock_regime,
                        reward_mode=reward_mode, reward_reference_ns=reward_reference_ns)
                    jobs.append({"id": ident, "root": str(root / ident),
                                 "requires": [training_id], "plan": plan,
                                 "stochastic_evaluation": True,
                                 "learning_curve_checkpoint_episodes": count})
                    validation_ids.append(ident)
            for label, method, mp, history in treatments + controls:
                ident = f"s{seed}_{label}_{split}"
                checkpoint = None
                depends = []
                if method not in NO_CHECKPOINT_METHODS:
                    training_id = train_ids[label]
                    depends.append(training_id)
                    checkpoint = str(root / training_id / "checkpoints"
                                     / f"episode_{train_episodes - 1:06d}")
                if split == "test":
                    depends.extend(validation_ids)
                else:
                    validation_ids.append(ident)
                plan = campaign_plan(
                    tasks=tasks, split=split, method=method, episodes=len(splits[split]),
                    calls_per_episode=calls, total_authorized_calls=None, seed=seed,
                    evaluation=True, checkpoint=checkpoint, hidden=64,
                    ppo_epochs=3, ppo_clip=.2, message_passing=mp, use_trial_history=history,
                    use_contract_features=label != "ppo_no_contract_features",
                    network_regime="cross_family", clock_regime=clock_regime,
                    reward_mode=reward_mode, reward_reference_ns=reward_reference_ns,
                )
                jobs.append({
                    "id": ident, "root": str(root / ident), "requires": sorted(set(depends)),
                    "plan": plan, "stochastic_evaluation": method not in BASELINE_METHODS,
                })
    # Seal every seed before any test job can execute. A test job never
    # unlocks another test job; ordering is still deterministic and acyclic.
    if profile == "full":
        development_ids = {j["id"] for j in jobs if j["plan"]["split"] != "test"}
        for job in jobs:
            if job["plan"]["split"] == "test":
                job["requires"] = sorted(development_ids)
    jobs.sort(key=lambda j: ("train", "validation", "test").index(j["plan"]["split"]))
    options = dict(profile=profile, seeds=list(seeds), clock_regime=clock_regime,
                   reward_mode=reward_mode, reward_reference_ns=reward_reference_ns,
                   ablations=ablations, vitis=vitis, timeout=timeout,
                   extended_controls=extended_controls, learning_curve=learning_curve,
                   bottleneck_control=bottleneck_control, contract_ablation=contract_ablation,
                   long_training=long_training,
                   smoke_plan_file=str(smoke_path) if smoke_path is not None else None)
    warm_registration=warm_start_contract(profile=profile,clock_regime=clock_regime,reward_mode=reward_mode,seeds=seeds,tasks=tasks,calls=calls)
    counts = {split: sum(j["plan"]["planned_max_original_vitis_calls"]
                        for j in jobs if j["plan"]["split"] == split)
              for split in splits}
    return {
        "schema": SCHEMA, "source_revision_sha": source_sha, "tasks": str(tasks_path),
        "task_manifest_sha256": sha256(_regular_file(tasks_path).read_bytes()).hexdigest(),
        "task_definitions": [t.metadata() for t in tasks],
        "graph_sha256_by_task": {task_id: digest for digest, task_id in hashes.items()},
        "ordered_topology_sha256_by_task": topologies,
        "operator_family_by_task": families,
        "heldout_topology_stratum_by_task": heldout_strata,
        "distinct_ordered_topologies_by_split": {split: len({topologies[t.id] for t in cohort})
                                                  for split, cohort in splits.items()},
        "root": str(root), "options": options, "jobs": jobs,
        "registered_contract_representation": {"schema": "fpgai-research/rl-logical-contract-features/v1",
            "ablation_enabled": contract_ablation, "source_only_features": True,
            "tensor_producer_last_reader_logical_ordinals_not_cycles": True,
            "lowered_tile_geometry_not_measured_qor": True},
        "registered_analysis": {**analysis_contract(),
            "primary_test_task_ids": [t.id for t in splits["test"] if t.id not in application_tasks],
            "application_models_secondary_only": True,
            "optimization_endpoint":("minimum_qualified_requested_hls_clock_period_ns" if reward_mode=="dense_frequency" else "minimum_qualified_hls_estimated_latency_ns"),
            "frequency_report_required":reward_mode=="dense_frequency",
            **({"primary_endpoint":"final_budget_feasibility_first_shortest_qualified_requested_period",
                "latency_endpoint":"secondary_latency_of_selected_fastest_clock_design",
                "frequency_endpoint":"1000_over_shortest_qualified_requested_period_mhz"} if reward_mode=="dense_frequency" else {})},
        "trained_application_kind_by_task": application_tasks,
        "workload_provenance_by_task": {t.id: ("trained_mnist" if t.id in application_tasks else "base_catalog") for t in tasks},
        "native_application_classification_accuracy_measured": False,
        "registered_search_efficiency": (search_efficiency_contract() if reward_mode != "dense_frequency" else None),
        "registered_warm_start": warm_registration,
        "registered_family_transfer":family_transfer_contract(tasks,families=families,seeds=seeds,warm=warm_registration,profile=profile),
        "registered_hybrid_physical":hybrid_physical_contract(tasks,seeds=seeds,families=families,strata=heldout_strata,
            application_tasks=application_tasks,profile=profile,warm=warm_registration),
        "registered_followup": followup_contract(tasks,seeds=seeds,families=families,strata=heldout_strata,
                                                  application_tasks=application_tasks,profile=profile,reward_mode=reward_mode),
        "registered_secondary_pareto": {"objectives": ["qualified_latency_ns", "lut", "ff", "dsp", "bram_18k", "uram"],
            "all_minimized": True, "only_qualified_original_trials": True,
            "scope": "per_heldout_task_seed_budget", "infeasible_has_empty_frontier": True,
            "hypervolume_computed": False, "training_reward_unchanged": True},
        "test_gate_requires_all_seeds_training_and_validation": profile == "full",
        "registered_episode_training": {"episodes_per_learned_treatment_seed":train_episodes,
            "native_calls_per_episode":calls,"initial_network_reset_each_episode":True,
            "shared_policy_weights_retained_across_episodes":True,
            "minimum_1000_episode_protocol":long_training,
            "repeated_graphs_not_independent_tasks":True},
        "registered_learning_curve": {"enabled": learning_curve,
            "split": "validation", "method": "ppo",
            "checkpoint_episodes": ([0, *milestones, train_episodes] if learning_curve else []),
            "fixed_final_checkpoint_only_on_test": True,
            "native_calls_for_intermediate_evaluation": len(seeds) * len(milestones) * len(splits["validation"]) * calls,
            "not_used_for_checkpoint_selection": True},
        "smoke_plan_sha256": smoke_hash,
        "full_native_execution_requires_accepted_smoke": profile == "full",
        "distinct_graphs_by_split": {k: len(v) for k, v in split_hashes.items()},
        "native_calls_by_split": counts, "total_native_call_budget": sum(counts.values()),
        "native_calls_by_planner": 0, "automatic_resume_supported": False,
        "explicit_episode_boundary_resume_supported": True,
        "test_reserved_for_full_profile": profile == "smoke",
        "physical_fpga_measurements": False,
    }


def _rebuild(saved):
    if saved.get("schema") != SCHEMA:
        raise ValueError("Unknown experiment plan schema")
    tasks = read_tasks(saved["tasks"])
    actual = build_plan(tasks, tasks_path=saved["tasks"], root=saved["root"],
                        source_sha=_source_revision(), **saved["options"])
    if actual != saved:
        raise ValueError("Preregistered experiment source, tasks or schedule changed")
    return tasks


def audit_job(job, tasks):
    root = Path(job["root"])
    metadata = json.loads(_regular_file(root / "campaign.json").read_text())
    for key, value in job["plan"].items():
        if key in ("source_only_plan", "native_execution_authorized"):
            continue
        if key not in metadata or metadata[key] != value:
            raise ValueError(f"Original job differs from preregistration: {job['id']} / {key}")
    if metadata.get("stochastic_evaluation") is not job["stochastic_evaluation"]:
        raise ValueError("Original job evaluation sampling differs from preregistration")
    count = job.get("learning_curve_checkpoint_episodes")
    checkpoint = job["plan"]["checkpoint_loaded_for_frozen_evaluation"]
    if checkpoint is not None:
        pm = metadata.get("frozen_checkpoint_manifest") or {}
        if pm.get("seed") != job["plan"]["seed"]:
            raise ValueError("Original frozen job checkpoint seed differs from preregistration")
    if count is not None:
        pm = metadata.get("frozen_checkpoint_manifest") or {}
        if (pm.get("episode") != count-1 or pm.get("seed") != job["plan"]["seed"]
                or pm.get("online_updates") != count * job["plan"]["ppo_epochs"]):
            raise ValueError("Frozen learning-curve checkpoint episode/seed/update count disagrees")
    receipt = audit_campaign(root=root, tasks=tasks)
    if receipt["status"] != "AUDITED_COMPLETE":
        raise ValueError(f"Original job not independently complete: {job['id']}")
    return receipt


def _case_tool_identity(trials):
    """Read original audited invocation identity; no vendor calls."""
    identities = set()
    for trial in trials:
        invocation = json.loads(_regular_file(Path(trial["native_case"]) / "vitis_invocation.json").read_text())
        version = invocation.get("tool_version_output")
        exe = invocation.get("executable")
        if not isinstance(version, str) or not version.strip() or not isinstance(exe, str) or not Path(exe).is_absolute():
            raise ValueError("Original Vitis executable/version provenance missing")
        identities.add((exe, version))
    if len(identities) != 1:
        raise ValueError("Original cases use differing Vitis versions/executables")
    exe, version = next(iter(identities))
    return {"executable": exe, "version_output": version}


def _case_bytes(case):
    total = 0
    for directory, _, files in os.walk(case, followlinks=False):
        for name in files:
            p = Path(directory) / name
            if not p.is_symlink() and p.is_file():
                total += p.stat().st_size
    return total


def verify_smoke_acceptance(saved):
    """Require audited measurement and feasible coverage, not favorable learning."""
    tasks = _rebuild(saved)
    if saved["options"]["profile"] != "smoke":
        raise ValueError("Smoke acceptance requires the original smoke profile")
    families = {t.id: onnx_operator_family(t.onnx) for t in tasks}
    coverage, identities, sizes, job_receipts = set(), [], [], []
    qualified = 0
    for job in saved["jobs"]:
        verdict = audit_job(job, tasks)
        trials = _read_jsonl(Path(job["root"]) / "trials.jsonl")
        identities.append(_case_tool_identity(trials))
        for trial in trials:
            sizes.append(_case_bytes(Path(trial["native_case"])))
            if trial["qualified"] is True:
                qualified += 1
                coverage.add((job["plan"]["split"], families[trial["task_id"]]))
        job_receipts.append({"job": job["id"],
                             "native_cases": verdict["original_native_cases_replayed"],
                             "qualified_cases": verdict["qualified_cases"]})
    required = {(t.split, families[t.id]) for t in tasks if t.split != "test"}
    if not required <= coverage:
        raise ValueError(f"Smoke lacks qualified split/family coverage: {sorted(required-coverage)}")
    if not identities or any(i != identities[0] for i in identities):
        raise ValueError("Smoke jobs use differing original Vitis tool identities")
    if len(sizes) != saved["total_native_call_budget"] or max(sizes, default=0) <= 0:
        raise ValueError("Original smoke case inventory/size differs from preregistered budget")
    return {"status": "AUDITED_SMOKE_ACCEPTED",
            "source_revision_sha": saved["source_revision_sha"],
            "qualified_calls": qualified, "original_calls": len(sizes),
            "coverage": [list(x) for x in sorted(coverage)],
            "largest_observed_case_bytes": max(sizes),
            "total_observed_case_bytes": sum(sizes),
            "tool_identity": identities[0], "jobs": job_receipts,
            "vendor_calls_by_acceptance": 0, "learning_superiority_claimed": False}


def _compatible_smoke_plan(saved, tasks):
    """Read-only prospective validation, without requiring native smoke results."""
    if saved["options"]["profile"] != "full":
        raise ValueError("Smoke compatibility requires full profile")
    smoke_path = saved["options"].get("smoke_plan_file")
    if not smoke_path:
        raise ValueError("Full native launch requires a pinned --smoke-plan")
    raw = _regular_file(Path(smoke_path)).read_bytes()
    if sha256(raw).hexdigest() != saved["smoke_plan_sha256"]:
        raise ValueError("Original smoke plan bytes changed")
    smoke = json.loads(raw)
    if smoke.get("options", {}).get("profile") != "smoke":
        raise ValueError("Full study requires a distinct smoke profile")
    for key in ("clock_regime", "reward_mode", "reward_reference_ns",
                "ablations", "extended_controls", "bottleneck_control", "contract_ablation", "vitis", "timeout"):
        if smoke["options"].get(key) != saved["options"].get(key):
            raise ValueError(f"Smoke and full study protocol differ: {key}")
    smoke_tasks = _rebuild(smoke)
    def cohort(t):
        return (t.part, t.resource_caps, t.max_absolute_error, t.max_parallel_units,
                t.initial_clock_ns if saved["options"]["clock_regime"] == "fixed" else None)
    if {cohort(t) for t in tasks} != {cohort(t) for t in smoke_tasks}:
        raise ValueError("Smoke and full hardware constraints differ")
    exposed = {onnx_structure_sha256(t.onnx) for t in smoke_tasks if t.split != "test"}
    heldout = {onnx_structure_sha256(t.onnx) for t in tasks if t.split != "train"}
    if exposed & heldout:
        raise ValueError("Smoke-exposed graph overlaps the full heldout cohort")
    return smoke


def _full_acceptance(saved, tasks):
    if saved["options"]["profile"] != "full":
        return None
    return verify_smoke_acceptance(_compatible_smoke_plan(saved, tasks))


def _check_full_launch(acceptance, *, vitis, root, calls):
    """Only explicit native launch may probe the installed vendor version."""
    resolved = shutil.which(vitis)
    identity = acceptance["tool_identity"]
    if resolved is None or str(Path(resolved).resolve()) != identity["executable"]:
        raise ValueError("Installed Vitis executable differs from accepted smoke")
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    probe = subprocess.run([resolved, "-version"], text=True, capture_output=True,
                           timeout=30, check=False, env=env)
    if probe.returncode != 0 or (probe.stdout or probe.stderr)[:4096] != identity["version_output"]:
        raise ValueError("Installed Vitis version differs from accepted smoke")
    location = Path(root).absolute()
    while not location.exists():
        location = location.parent
    # Smoke-derived storage floor, not a guarantee of full case size.
    minimum = (3 * acceptance["largest_observed_case_bytes"] * calls + 1) // 2 + 1024**3
    available = shutil.disk_usage(location).free
    if available < minimum:
        raise ValueError(f"Insufficient disk for authorized segment: need at least {minimum}, free {available}")
    return {"free_bytes": available, "smoke_based_minimum_free_bytes": minimum}


def _validate_job_admission(saved, job, authorized_calls, *, resume=False, stop_after_episodes=None):
    plan = job["plan"]
    if type(authorized_calls) is not int or authorized_calls < 0:
        raise ValueError("Exact preregistered job-call authorization required")
    if stop_after_episodes is not None and (type(stop_after_episodes) is not int or stop_after_episodes < 1):
        raise ValueError("Positive completed-episode segment size required")
    if not resume:
        segment = min(plan["episodes"], stop_after_episodes or plan["episodes"])
        if authorized_calls != segment * plan["original_vitis_calls_per_episode"]:
            raise ValueError("Exact preregistered job-call authorization required")
        if Path(job["root"]).exists() or Path(job["root"]).is_symlink():
            raise FileExistsError("Original native job already exists; audit or explicitly resume")
    if shutil.which(saved["options"]["vitis"]) is None:
        raise FileNotFoundError("Configured original Vitis executable is unavailable")

def _execute_admitted_job(saved, job, tasks, authorized_calls, *, acceptance, audited,
                          resume=False, stop_after_episodes=None):
    """Private, process-local admission context. Never read a cached audit."""
    _validate_job_admission(saved, job, authorized_calls, resume=resume,
                            stop_after_episodes=stop_after_episodes)
    if not set(job["requires"]) <= audited:
        raise ValueError(f"Prerequisite audit missing for {job['id']}")
    if saved["options"]["profile"]=="full" and acceptance is None:
        raise ValueError("Full job requires independently accepted smoke")
    plan=job["plan"]
    storage = (_check_full_launch(acceptance, vitis=saved["options"]["vitis"],
                                  root=job["root"], calls=authorized_calls)
               if acceptance is not None else None)
    result = run_campaign(
        tasks=tasks, plan=plan, output_root=job["root"],
        authorized_calls=authorized_calls,
        checkpoint=plan["checkpoint_loaded_for_frozen_evaluation"],
        vitis=saved["options"]["vitis"], timeout=saved["options"]["timeout"],
        stochastic_evaluation=job["stochastic_evaluation"],
        resume=resume, stop_after_episodes=stop_after_episodes,
    )
    if result["status"] == "PAUSED_AT_COMPLETED_EPISODE_BOUNDARY":
        audit = audit_campaign(root=job["root"], tasks=tasks, allow_incomplete=True)
    else:
        audit = audit_job(job, tasks)
    if acceptance is not None:
        trials = _read_jsonl(Path(job["root"]) / "trials.jsonl")
        if _case_tool_identity(trials) != acceptance["tool_identity"]:
            raise ValueError("Original full-study Vitis identity changed relative to smoke")
    return {"job": job["id"], "native_summary": result, "independent_audit": audit,
            "full_launch_storage_check": storage}



def execute_job(saved, ident, authorized_calls, *, resume=False, stop_after_episodes=None):
    tasks = _rebuild(saved)
    by_id = {j["id"]: j for j in saved["jobs"]}
    if ident not in by_id:
        raise ValueError("Unknown preregistered job")
    job=by_id[ident]
    with exclusive_job(saved["root"],"main_study"):
        _validate_job_admission(saved,job,authorized_calls,resume=resume,
                                stop_after_episodes=stop_after_episodes)
        acceptance=_full_acceptance(saved,tasks)
        audited=set()
        for dependency in job["requires"]:
            predecessor=by_id[dependency]
            audit_job(predecessor,tasks)
            if acceptance is not None and _case_tool_identity(
                    _read_jsonl(Path(predecessor["root"])/"trials.jsonl"))!=acceptance["tool_identity"]:
                raise ValueError("Prerequisite Vitis identity differs from accepted smoke")
            audited.add(dependency)
        return _execute_admitted_job(saved,job,tasks,authorized_calls,acceptance=acceptance,
                                     audited=audited,resume=resume,stop_after_episodes=stop_after_episodes)


def experiment_status(saved):
    _rebuild(saved)
    rows = []
    for job in saved["jobs"]:
        root = Path(job["root"])
        if root.is_symlink():
            state = "UNSAFE_EXISTING_ROOT"
        elif not root.exists():
            state = "NOT_RUN"
        elif (root / "summary.json").is_file():
            state = "COMPLETED_SUMMARY_PRESENT_REQUIRES_AUDIT"
        else:
            state = "INCOMPLETE_REQUIRES_EXPLICIT_AUDIT_OR_RESUME"
        rows.append({"id": job["id"], "status": state,
                     "planned_native_calls": job["plan"]["planned_max_original_vitis_calls"],
                     "requires": job["requires"]})
    by_id = {j["id"]: j for j in saved["jobs"]}
    phase_budgets = {split: sum(row["planned_native_calls"] for row in rows
                       if row["status"] == "NOT_RUN" and by_id[row["id"]]["plan"]["split"] == split)
                     for split in ("train", "validation", "test")}
    return {"source_revision_sha": saved["source_revision_sha"], "jobs": rows,
            "fresh_native_calls_by_phase": phase_budgets,
            "fresh_job_native_calls": sum(j["planned_native_calls"] for j in rows
                                           if j["status"] == "NOT_RUN"),
            "native_calls_by_status": 0, "completed_summaries_are_not_audit": True}


def run_smoke(saved, authorized_calls):
    """Foreground all-fresh remaining smoke jobs, exact aggregate authorization.

    Completed jobs are independently audited and never rerun. Partial jobs
    are never automatically resumed or overwritten. Full plans are excluded.
    """
    tasks = _rebuild(saved)
    if saved["options"]["profile"] != "smoke":
        raise ValueError("Bulk foreground launch is restricted to the smoke profile")
    pending = []
    completed = []
    for job in saved["jobs"]:
        root = Path(job["root"])
        if root.is_symlink():
            raise ValueError("Unsafe existing smoke job root")
        if root.exists():
            if not (root / "summary.json").is_file():
                raise ValueError(f"Existing incomplete job {job['id']}; explicitly audit/resume it before bulk smoke")
            audit_job(job, tasks)
            completed.append(job["id"])
        else:
            pending.append(job)
    expected = sum(j["plan"]["planned_max_original_vitis_calls"] for j in pending)
    if type(authorized_calls) is not int or authorized_calls != expected:
        raise ValueError(f"Exact remaining fresh smoke authorization required: {expected} original Vitis calls")
    launched = []
    for job in pending:
        ident = job["id"]
        receipt = execute_job(saved, ident, job["plan"]["planned_max_original_vitis_calls"])
        if receipt["independent_audit"]["status"] != "AUDITED_COMPLETE":
            raise RuntimeError(f"Smoke job {ident} did not independently complete")
        launched.append(ident)
    acceptance = verify_smoke_acceptance(saved)
    return {"status": "AUDITED_SMOKE_ACCEPTED", "previously_completed_jobs": completed,
            "newly_completed_jobs": launched, "authorized_additional_calls": expected,
            "acceptance": acceptance}


def run_phase(saved, phase, authorized_calls):
    """Run only fresh jobs of one full-study phase, with exact budget.

    All earlier phases must be independently complete before starting.
    Existing partial roots require explicit single-job resume. No scheduling,
    implicit retry, phase chaining, test-driven selection or background work.
    """
    tasks = _rebuild(saved)
    with exclusive_job(saved["root"],"main_study"):
        return _run_phase_locked(saved,tasks,phase,authorized_calls)


def _run_phase_locked(saved,tasks,phase,authorized_calls):
    phases = ("train", "validation", "test")
    if saved["options"]["profile"] != "full" or phase not in phases:
        raise ValueError("Phase execution requires a full plan and explicit phase")
    order = phases.index(phase)
    jobs = saved["jobs"]
    current = [j for j in jobs if j["plan"]["split"] == phase]
    if not current:
        raise ValueError("Selected phase contains no registered jobs")
    predecessors = [j for j in jobs if phases.index(j["plan"]["split"]) < order]
    pending, completed = [], []
    for job in current:
        root = Path(job["root"])
        if root.is_symlink():
            raise ValueError("Unsafe existing phase job root")
        if not root.exists():
            pending.append(job)
        elif (root / "summary.json").is_file() and not (root / "summary.json").is_symlink():
            completed.append(job)
        else:
            raise ValueError(f"Existing incomplete job {job['id']}; explicitly audit/resume before phase")
    expected = sum(j["plan"]["planned_max_original_vitis_calls"] for j in pending)
    if type(authorized_calls) is not int or authorized_calls != expected:
        raise ValueError(f"Exact remaining fresh {phase} authorization required: {expected} original Vitis calls")
    # Reject blocked predecessors before *any* original calls, including
    # classical validation jobs without an individual training dependency.
    acceptance = _full_acceptance(saved, tasks)
    audited = set()
    for job in predecessors + completed:
        if not Path(job["root"]).is_dir() or Path(job["root"]).is_symlink():
            raise ValueError(f"Earlier or completed phase job missing: {job['id']}")
        if not set(job["requires"]) <= audited:
            raise ValueError(f"Prerequisite audit missing for {job['id']}")
        receipt = audit_job(job, tasks)
        if receipt["status"] != "AUDITED_COMPLETE":
            raise ValueError(f"Phase prerequisite not independently complete: {job['id']}")
        if _case_tool_identity(_read_jsonl(Path(job["root"]) / "trials.jsonl")) != acceptance["tool_identity"]:
            raise ValueError("Phase prerequisite original Vitis identity differs from smoke")
        audited.add(job["id"])
    launched = []
    for job in pending:
        if not set(job["requires"]) <= audited:
            raise ValueError(f"Prerequisite audit missing for {job['id']}")
        receipt = _execute_admitted_job(saved,job,tasks,job["plan"]["planned_max_original_vitis_calls"],
                                        acceptance=acceptance,audited=audited)
        if receipt["independent_audit"]["status"] != "AUDITED_COMPLETE":
            raise RuntimeError(f"Phase job {job['id']} did not independently complete")
        launched.append(job["id"])
        audited.add(job["id"])
    return {"status": "AUDITED_PHASE_COMPLETE", "phase": phase,
            "previously_completed_jobs": [j["id"] for j in completed],
            "newly_completed_jobs": launched, "authorized_additional_calls": expected,
            "other_phases_launched": False, "automatic_resume": False,
            "smoke_acceptance_reused_within_locked_phase_only": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks")
    parser.add_argument("--smoke-plan", help="Pin an accepted original smoke plan for full native execution")
    parser.add_argument("--root", help="Prospective native experiment root")
    parser.add_argument("--plan-file", required=True, help="Create-only preregistered plan JSON")
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--clock-regime", choices=("fixed", "search", "task_fixed"), default="fixed")
    parser.add_argument("--reward-mode", choices=("best_improvement", "dense_latency", "dense_frequency"), default="dense_latency")
    parser.add_argument("--reward-reference-ns", type=float, default=10000.)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--contract-ablation", action="store_true",
                        help="Include PPO with logical compiler contract features masked")
    parser.add_argument("--bottleneck-control", action="store_true",
                        help="Include audited pressure-guided coordinate baseline (not AutoDSE)")
    parser.add_argument("--learning-curve", action="store_true",
                        help="Full profile only: preregister frozen 25/50/75%% PPO validation checkpoints")
    parser.add_argument("--long-training", action="store_true", help="Full profile: 1000 training episodes per learned treatment and seed")
    parser.add_argument("--extended-controls", action="store_true",
                        help="Also include GP-UCB, Parzen local and elite mutation controls")
    parser.add_argument("--vitis", default="vitis_hls")
    parser.add_argument("--timeout", type=int, default=7200)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-job", help="Execute ONE preregistered foreground job")
    mode.add_argument("--audit-job", help="Audit ONE existing original job, zero Vitis calls")
    mode.add_argument("--acceptance", action="store_true", help="Read-only audit of all original smoke jobs")
    mode.add_argument("--status", action="store_true", help="Read-only job inventory and fresh-job call budget")
    mode.add_argument("--run-smoke", action="store_true", help="Run remaining fresh smoke jobs in foreground with exact aggregate authorization")
    mode.add_argument("--run-phase", choices=("train", "validation", "test"),
                      help="Run one full-study phase in foreground with exact remaining fresh call budget")
    mode.add_argument("--resume-job", help="Continue ONE job from an independently audited episode boundary")
    parser.add_argument("--stop-after-episodes", type=int)
    parser.add_argument("--authorize-calls", type=int)
    args = parser.parse_args(argv)
    try:
        path = Path(args.plan_file).expanduser().absolute()
        if args.stop_after_episodes is not None and not (args.run_job or args.resume_job):
            raise ValueError("Segment size requires run/resume job")
        if args.run_job or args.audit_job or args.resume_job or args.acceptance or args.status or args.run_smoke or args.run_phase:
            saved = json.loads(_regular_file(path).read_text())
            if args.tasks or args.root or args.smoke_plan or args.long_training:
                raise ValueError("Existing plan pins original manifest, root and smoke reference")
            if args.run_job or args.resume_job:
                result = execute_job(saved, args.run_job or args.resume_job,
                                     args.authorize_calls, resume=bool(args.resume_job),
                                     stop_after_episodes=args.stop_after_episodes)
            elif args.run_smoke:
                result = run_smoke(saved, args.authorize_calls)
            elif args.run_phase:
                result = run_phase(saved, args.run_phase, args.authorize_calls)
            elif args.status:
                if args.authorize_calls is not None:
                    raise ValueError("Read-only status needs no native call authorization")
                result = experiment_status(saved)
            elif args.acceptance:
                if args.authorize_calls is not None:
                    raise ValueError("Read-only acceptance needs no native call authorization")
                result = verify_smoke_acceptance(saved)
            else:
                if args.authorize_calls is not None:
                    raise ValueError("Read-only audit needs no native call authorization")
                tasks = _rebuild(saved)
                jobs = {j["id"]: j for j in saved["jobs"]}
                if args.audit_job not in jobs:
                    raise ValueError("Unknown preregistered job")
                result = audit_job(jobs[args.audit_job], tasks)
        else:
            if args.authorize_calls is not None or not args.tasks or not args.root:
                raise ValueError("Planning requires tasks/root and no native authorization")
            if path.exists() or path.is_symlink() or Path(args.root).expanduser().exists():
                raise FileExistsError("Experiment plan and native root must be fresh")
            tasks = read_tasks(Path(args.tasks).expanduser().absolute())
            saved = build_plan(
                tasks, tasks_path=args.tasks, root=args.root, source_sha=_source_revision(),
                profile=args.profile, seeds=args.seed or ([111] if args.profile == "smoke"
                                                         else [111, 222, 333]),
                clock_regime=args.clock_regime, reward_mode=args.reward_mode,
                reward_reference_ns=args.reward_reference_ns, ablations=args.ablations,
                vitis=args.vitis, timeout=args.timeout,
                extended_controls=args.extended_controls,
                smoke_plan_file=args.smoke_plan, learning_curve=args.learning_curve,
                bottleneck_control=args.bottleneck_control, contract_ablation=args.contract_ablation,
                long_training=args.long_training,
            )
            preflight = source_preflight(
                tasks, clock_regime=args.clock_regime, reward_mode=args.reward_mode,
                reward_reference_ns=args.reward_reference_ns,
                calls_per_episode=saved["jobs"][0]["plan"]["original_vitis_calls_per_episode"],
                policy_plans=[job["plan"] for job in saved["jobs"]],
            )
            if args.profile == "full" and args.smoke_plan:
                _compatible_smoke_plan(saved, tasks)
            _write_json_new(path, saved)
            result = {"plan_file": str(path), "preflight": preflight,
                      "native_calls_by_split": saved["native_calls_by_split"],
                      "total_native_call_budget": saved["total_native_call_budget"],
                      "jobs": [{"id": j["id"], "requires": j["requires"],
                                "authorized_calls_required": j["plan"]["planned_max_original_vitis_calls"]}
                               for j in saved["jobs"]]}
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        print(f"Hardware experiment stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
