"""Preregister matched hardware RL experiments; run exactly one authorized job.

No scheduler, implicit native calls, proxy reward, or automatic resume.
Every job uses the canonical hardware_campaign runner and independent replay.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from .hardware_campaign import (
    campaign_plan, read_tasks, run_campaign, audit_campaign, source_preflight,
    _regular_file, _source_revision, _write_json_new,
)
from .hardware_regimes import onnx_structure_sha256
from ..agents.hardware_algorithms import BASELINE_METHODS, EXTENDED_BASELINES, NO_CHECKPOINT_METHODS

SCHEMA = "fpgai-research/hardware-rl-experiment/v1"
LEARNED = ("actor_critic", "reinforce", "ppo")
CONTROLS = ("random", "local_adaptive", "bayes_linear", "untrained_gnn")


def build_plan(tasks, *, tasks_path, root, source_sha, profile, seeds,
               clock_regime, reward_mode, reward_reference_ns, ablations,
               vitis, timeout, extended_controls=False):
    if profile not in ("smoke", "full"):
        raise ValueError("Unknown experiment profile")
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
    split_hashes = {k: set() for k in splits}
    for task in tasks:
        digest = onnx_structure_sha256(task.onnx)
        if digest in hashes:
            raise ValueError("Experiment requires unique graph structures, not merely different weights")
        hashes[digest] = task.id
        split_hashes[task.split].add(digest)
    if profile == "smoke" and any(len(v) != 2 for v in splits.values()):
        raise ValueError("Smoke uses exactly two tasks per split; use the six-graph demo catalog")
    if profile == "full" and len(split_hashes["train"]) < 100:
        raise ValueError("Full protocol requires at least 100 distinct training graphs")
    if profile == "full" and any(len(split_hashes[k]) < 10 for k in ("validation", "test")):
        raise ValueError("Full protocol requires at least ten unique graphs in each heldout split")
    # Use every training graph at least once. Never describe repetitions as
    # independent graph generalization.
    train_episodes = len(splits["train"])
    calls = 2 if profile == "smoke" else 10
    root = Path(root).expanduser().absolute()
    tasks_path = Path(tasks_path).expanduser().absolute()
    treatments = [(m, m, True, True) for m in LEARNED]
    if ablations:
        treatments.extend([("ppo_no_message_passing", "ppo", False, True),
                           ("ppo_no_trial_history", "ppo", True, False)])
    control_methods = (*CONTROLS, *EXTENDED_BASELINES) if extended_controls else CONTROLS
    controls = [(m, m, True, True) for m in control_methods]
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
                network_regime="cross_family", clock_regime=clock_regime,
                reward_mode=reward_mode, reward_reference_ns=reward_reference_ns,
            )
            train_ids[label] = ident
            jobs.append({"id": ident, "root": str(out), "requires": [],
                         "plan": plan, "stochastic_evaluation": False})
        validation_ids = []
        for split in (("validation",) if profile == "smoke" else ("validation", "test")):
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
                    network_regime="cross_family", clock_regime=clock_regime,
                    reward_mode=reward_mode, reward_reference_ns=reward_reference_ns,
                )
                jobs.append({
                    "id": ident, "root": str(root / ident), "requires": sorted(set(depends)),
                    "plan": plan, "stochastic_evaluation": method not in BASELINE_METHODS,
                })
    options = dict(profile=profile, seeds=list(seeds), clock_regime=clock_regime,
                   reward_mode=reward_mode, reward_reference_ns=reward_reference_ns,
                   ablations=ablations, vitis=vitis, timeout=timeout,
                   extended_controls=extended_controls)
    counts = {split: sum(j["plan"]["planned_max_original_vitis_calls"]
                        for j in jobs if j["plan"]["split"] == split)
              for split in splits}
    return {
        "schema": SCHEMA, "source_revision_sha": source_sha, "tasks": str(tasks_path),
        "task_manifest_sha256": sha256(_regular_file(tasks_path).read_bytes()).hexdigest(),
        "task_definitions": [t.metadata() for t in tasks],
        "graph_sha256_by_task": {task_id: digest for digest, task_id in hashes.items()},
        "root": str(root), "options": options, "jobs": jobs,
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
    receipt = audit_campaign(root=root, tasks=tasks)
    if receipt["status"] != "AUDITED_COMPLETE":
        raise ValueError(f"Original job not independently complete: {job['id']}")
    return receipt


def execute_job(saved, ident, authorized_calls, *, resume=False, stop_after_episodes=None):
    tasks = _rebuild(saved)
    by_id = {j["id"]: j for j in saved["jobs"]}
    if ident not in by_id:
        raise ValueError("Unknown preregistered job")
    job = by_id[ident]
    plan = job["plan"]
    if type(authorized_calls) is not int or authorized_calls < 0:
        raise ValueError("Exact preregistered job-call authorization required")
    if not resume:
        segment = min(plan["episodes"], stop_after_episodes or plan["episodes"])
        if authorized_calls != segment * plan["original_vitis_calls_per_episode"]:
            raise ValueError("Exact preregistered job-call authorization required")
        if Path(job["root"]).exists() or Path(job["root"]).is_symlink():
            raise FileExistsError("Original native job already exists; audit or explicitly resume")
    from shutil import which
    if which(saved["options"]["vitis"]) is None:
        raise FileNotFoundError("Configured original Vitis executable is unavailable")
    for dependency in job["requires"]:
        predecessor = by_id[dependency]
        audit_job(predecessor, tasks)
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
    return {"job": ident, "native_summary": result, "independent_audit": audit}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks")
    parser.add_argument("--root", help="Prospective native experiment root")
    parser.add_argument("--plan-file", required=True, help="Create-only preregistered plan JSON")
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--clock-regime", choices=("fixed", "search", "task_fixed"), default="fixed")
    parser.add_argument("--reward-mode", choices=("best_improvement", "dense_latency"), default="dense_latency")
    parser.add_argument("--reward-reference-ns", type=float, default=10000.)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--extended-controls", action="store_true",
                        help="Also include GP-UCB, Parzen local and elite mutation controls")
    parser.add_argument("--vitis", default="vitis_hls")
    parser.add_argument("--timeout", type=int, default=7200)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-job", help="Execute ONE preregistered foreground job")
    mode.add_argument("--audit-job", help="Audit ONE existing original job, zero Vitis calls")
    mode.add_argument("--resume-job", help="Continue ONE job from an independently audited episode boundary")
    parser.add_argument("--stop-after-episodes", type=int)
    parser.add_argument("--authorize-calls", type=int)
    args = parser.parse_args(argv)
    try:
        path = Path(args.plan_file).expanduser().absolute()
        if args.stop_after_episodes is not None and not (args.run_job or args.resume_job):
            raise ValueError("Segment size requires run/resume job")
        if args.run_job or args.audit_job or args.resume_job:
            saved = json.loads(_regular_file(path).read_text())
            if args.tasks or args.root:
                raise ValueError("Existing plan pins original manifest and root")
            if args.run_job or args.resume_job:
                result = execute_job(saved, args.run_job or args.resume_job,
                                     args.authorize_calls, resume=bool(args.resume_job),
                                     stop_after_episodes=args.stop_after_episodes)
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
            )
            preflight = source_preflight(
                tasks, clock_regime=args.clock_regime, reward_mode=args.reward_mode,
                reward_reference_ns=args.reward_reference_ns,
                calls_per_episode=2 if args.profile == "smoke" else 10,
            )
            _write_json_new(path, saved)
            result = {"plan_file": str(path), "preflight": preflight,
                      "native_calls_by_split": saved["native_calls_by_split"],
                      "total_native_call_budget": saved["total_native_call_budget"],
                      "jobs": [{"id": j["id"], "requires": j["requires"],
                                "authorized_calls_required": j["plan"]["planned_max_original_vitis_calls"]}
                               for j in saved["jobs"]]}
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        print(f"Hardware experiment stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
