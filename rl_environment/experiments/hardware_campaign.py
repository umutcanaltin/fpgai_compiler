"""HW-RL-05: bounded, foreground native-HLS multi-network RL campaigns.

Plan is read-only and invokes ZERO vendor programs. Native campaigns need
explicit --execute-native, the exact full call budget, a clean Git source
revision, and a fresh output root. Old source-pinned studies are immutable.

Trainable methods: shared GNN one-step actor-critic, episodic REINFORCE with
a learned baseline, and real clipped PPO. Random and no-message-passing
controls share the same compiler legal masks, clock bounds, HLS gates and
task schedule. No surrogate latency, cached native reward or fake hardware.

A completed campaign is NOT scientific evidence until independently audited.
Private checkpoints are evaluation-only NPZ; a separate optimizer/RNG snapshot
supports explicit continuation only at independently audited completed episode boundaries.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from math import isfinite
from pathlib import Path
import re
import sys

import numpy as np

from fpgai_research.frontend.onnx import load_onnx
from fpgai_research.architecture.resolver import TargetLimits

from ..agents.hardware_algorithms import (
    METHODS, BASELINE_METHODS, NO_CHECKPOINT_METHODS, AdaptiveHardwareSearch, HardwareEpisodicTrainer, RandomHardwarePolicy,
    create_hardware_method,
)
from ..infrastructure.hardware_checkpoint import save_training_state, load_training_state
from ..agents.hardware_agent import original_hls_diagnostics
from ..environments.hardware_gym import GymHardwareNativeEnv, MAX_ACTIONS, _validated_native_result
from ..infrastructure.hardware_native import _regular_file, audit_native_case, planned_case
from ..environments.hardware_space import (
    HardwareEdit, candidate_actions, initial_state, transition, compile_state, source_novel_walk,
)
from ..reward import (
    HARDWARE_REWARD_MODES, DEFAULT_HARDWARE_REFERENCE_NS,
    hardware_reward_contract, hardware_trial_reward,
)
from ..study import _append_jsonl, _source_revision, _write_json_new
from .hardware_regimes import (
    CLOCK_REGIMES, NETWORK_REGIMES, validate_experiment_regimes, onnx_structure_sha256,
)

TASK_SCHEMA = "fpgai-research/hardware-rl-tasks/v1"
CAMPAIGN_SCHEMA = "fpgai-research/hardware-rl-campaign/v1"
SPLITS = ("train", "validation", "test")
_TASK_KEYS = frozenset((
    "id", "split", "onnx", "samples", "part", "resource_caps",
    "max_absolute_error", "initial_clock_ns", "max_parallel_units", "trained_mnist_directory",
))


@dataclass(frozen=True)
class HardwareTask:
    id: str
    split: str
    onnx: Path
    samples: Path
    part: str
    resource_caps: tuple[int, int, int, int, int]
    max_absolute_error: float
    initial_clock_ns: float
    max_parallel_units: int
    onnx_sha256: str
    samples_sha256: str
    trained_mnist_directory: Path | None = None
    trained_mnist_kind: str | None = None
    trained_mnist_asset_sha256: str | None = None

    def metadata(self) -> dict:
        """JSON-native provenance; persisted and replayed representations match."""
        return {
            key: (str(value) if isinstance(value, Path)
                  else list(value) if isinstance(value, tuple) else value)
            for key, value in asdict(self).items()
        }


def _file_hash(path: Path) -> str:
    return sha256(_regular_file(path).read_bytes()).hexdigest()


def _policy_digest(agent):
    """Stable named tensor digest, independent of NPZ container timestamps."""
    if isinstance(agent, RandomHardwarePolicy):
        return None
    digest = sha256()
    for name, tensor in sorted(agent.policy.state_dict().items()):
        array = np.ascontiguousarray(tensor.detach().cpu().numpy())
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite policy tensor cannot enter original campaign")
        descriptor = json.dumps([name, array.dtype.str, list(array.shape)],
                                separators=(",", ":"), ensure_ascii=True).encode()
        digest.update(len(descriptor).to_bytes(8, "big"))
        digest.update(descriptor)
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _runtime_identity():
    """Record the numerical execution environment; never infer GPU results."""
    import platform
    from importlib.metadata import version, PackageNotFoundError
    from ..agents.hardware_agent import torch
    versions = {}
    for package in ("numpy", "onnx", "gymnasium", "torch"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "machine": platform.machine(),
            "packages": versions, "policy_device": "cpu",
            "torch_threads": torch.get_num_threads() if torch is not None else None,
            "torch_interop_threads": torch.get_num_interop_threads() if torch is not None else None,
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled() if torch is not None else None}


def read_tasks(path: str | Path) -> tuple[HardwareTask, ...]:
    """Validate immutable task inputs and prohibit train/heldout overlap."""
    source = _regular_file(Path(path).expanduser().absolute(), max_bytes=1_000_000)
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) != {"schema", "tasks"}:
        raise ValueError("Expected exact hardware RL task schema and tasks")
    if document["schema"] != TASK_SCHEMA:
        raise ValueError("Unknown hardware RL task schema")
    records = document["tasks"]
    if not isinstance(records, list) or not 1 <= len(records) <= 512:
        raise ValueError("Expected 1..512 bounded task records")
    result = []
    ids = set()
    fingerprint_splits = {}
    for record in records:
        if (not isinstance(record, dict)
                or not {"id", "split", "onnx", "samples", "part",
                        "resource_caps", "max_absolute_error"} <= record.keys()
                or set(record) - _TASK_KEYS):
            raise ValueError("Task record has missing or unsupported fields")
        name = record["id"]
        split = record["split"]
        if (not isinstance(name, str)
                or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name) is None
                or name in ids or split not in SPLITS):
            raise ValueError("Task ID must be unique/safe with an explicit split")
        ids.add(name)
        if not all(isinstance(record[k], str) and record[k]
                   for k in ("onnx", "samples", "part")):
            raise ValueError("Task source paths/FPGA part must be nonempty strings")
        onnx = _regular_file(source.parent / record["onnx"])
        samples = _regular_file(source.parent / record["samples"])
        caps = record["resource_caps"]
        if (not isinstance(caps, list) or len(caps) != 5
                or any(type(v) is not int or v < 0 for v in caps)):
            raise ValueError("Exactly five explicit nonnegative native resource caps required")
        eps = record["max_absolute_error"]
        clock = record.get("initial_clock_ns", 14.)
        max_pe = record.get("max_parallel_units", 8)
        if (type(eps) not in (int, float) or not isfinite(eps) or eps <= 0
                or type(clock) not in (int, float) or not isfinite(clock)
                or clock != round(float(clock), 2)
                or not 2. <= clock <= 32.
                or type(max_pe) is not int or not 1 <= max_pe <= 128):
            raise ValueError("Invalid numerical error, initial clock, or parallelism bound")
        model_hash = _file_hash(onnx)
        data_hash = _file_hash(samples)
        if model_hash in fingerprint_splits and fingerprint_splits[model_hash] != split:
            raise ValueError("Identical ONNX bytes cannot occur across train/heldout splits")
        fingerprint_splits[model_hash] = split
        asset_directory = asset_kind = asset_digest = None
        if "trained_mnist_directory" in record:
            if split != "test" or not isinstance(record["trained_mnist_directory"], str) or not record["trained_mnist_directory"]:
                raise ValueError("Trained MNIST supplement is reserved for heldout test only")
            from .hardware_trained_assets import verify_asset_task
            asset_directory = (source.parent / record["trained_mnist_directory"]).absolute()
            asset_kind, asset_digest = verify_asset_task(asset_directory, onnx, samples)
        result.append(HardwareTask(
            name, split, onnx, samples, record["part"], tuple(caps),
            float(eps), float(clock), max_pe, model_hash, data_hash,
            asset_directory, asset_kind, asset_digest
        ))
    return tuple(result)


def episode_schedule(tasks: tuple[HardwareTask, ...], *,
                     split: str, episodes: int, seed: int):
    if split not in SPLITS or type(episodes) is not int or not 1 <= episodes <= 1000:
        raise ValueError("Split and bounded episode count required")
    if type(seed) is not int or not 0 <= seed <= 2**31:
        raise ValueError("Explicit bounded schedule seed required")
    selected = sorted((task for task in tasks if task.split == split),
                      key=lambda task: task.id)
    if not selected:
        raise ValueError("No tasks in the requested split")
    # The *same* task order for every method given the same schedule seed.
    rng = np.random.default_rng(seed)
    order = []
    while len(order) < episodes:
        permutation = rng.permutation(len(selected))
        order.extend(selected[int(i)] for i in permutation)
    return tuple(order[:episodes])


def campaign_plan(*, tasks, split, method, episodes, calls_per_episode,
                  total_authorized_calls, seed, evaluation,
                  checkpoint, hidden, ppo_epochs, ppo_clip,
                  message_passing=True, use_trial_history=True, use_contract_features=True,
                  network_regime="auto", clock_regime="search",
                  reward_mode="best_improvement",
                  reward_reference_ns=DEFAULT_HARDWARE_REFERENCE_NS):
    if method not in METHODS:
        raise ValueError("Unsupported hardware optimization method")
    if any(type(x) is not bool for x in (evaluation, message_passing, use_trial_history, use_contract_features)):
        raise ValueError("Evaluation and representation flags must be typed booleans")
    if type(episodes) is not int or not 1 <= episodes <= 1000:
        raise ValueError("Explicit bounded integer episode count required")
    if split in ("validation", "test") and not evaluation:
        raise ValueError("Heldout validation/test tasks require frozen --evaluation; training is forbidden")
    if (type(calls_per_episode) is not int
            or not 1 <= calls_per_episode <= 30):
        raise ValueError("Native calls per episode must be in [1,30]")
    total = episodes * calls_per_episode
    # Long paper training is still bounded, with explicit per-segment authorization.
    maximum = 10000 if (split == "train" and not evaluation and method not in NO_CHECKPOINT_METHODS and episodes == 1000) else 5000
    if total > maximum:
        raise ValueError(f"Campaign exceeds prospective {maximum}-call safety cap")
    if total_authorized_calls is not None and (
            type(total_authorized_calls) is not int
            or total_authorized_calls != total):
        raise ValueError("Authorized original Vitis budget must match planned calls exactly")
    if method in NO_CHECKPOINT_METHODS and checkpoint is not None:
        raise ValueError("Classical or untrained control cannot load a trained checkpoint")
    if method == "untrained_gnn" and not evaluation:
        raise ValueError("Untrained GNN control requires frozen --evaluation")
    if evaluation and method not in NO_CHECKPOINT_METHODS and checkpoint is None:
        raise ValueError("Frozen neural-policy evaluation requires an original private checkpoint")
    if not evaluation and checkpoint is not None:
        raise ValueError("Training from scratch cannot load a prior checkpoint")
    if type(hidden) is not int or not 8 <= hidden <= 512:
        raise ValueError("GNN hidden width must be in [8,512]")
    if type(ppo_epochs) is not int or not 1 <= ppo_epochs <= 8:
        raise ValueError("PPO epochs must be in [1,8]")
    if type(ppo_clip) not in (float, int) or not .05 <= ppo_clip <= .4:
        raise ValueError("PPO clip must be in [0.05,0.4]")
    schedule = episode_schedule(tasks, split=split, episodes=episodes, seed=seed)
    unique_tasks = len({task.id for task in schedule})
    regime = validate_experiment_regimes(
        schedule, network_regime=network_regime, clock_regime=clock_regime,
    )
    reward = hardware_reward_contract(
        mode=reward_mode, reference_ns=reward_reference_ns,
    )
    if reward_mode == "dense_frequency" and clock_regime != "search":
        raise ValueError("Frequency optimization requires learned-clock search regime")
    return {
        **regime,
        **reward,
        "schema": CAMPAIGN_SCHEMA,
        "method": method,
        "policy_update_schedule": ("frozen_or_classical" if evaluation or method in NO_CHECKPOINT_METHODS else "complete_audited_episode_only"),
        "baseline_adapts_within_episode": method in BASELINE_METHODS and method != "random",
        "untrained_gnn_control": method == "untrained_gnn",
        "split": split,
        "evaluation": bool(evaluation),
        "seed": seed,
        "episodes": episodes,
        "original_vitis_calls_per_episode": calls_per_episode,
        "planned_max_original_vitis_calls": total,
        "unique_network_task_ids": unique_tasks,
        "task_repetitions": episodes - unique_tasks,
        "schedule": [task.id for task in schedule],
        "hidden": hidden,
        "ppo_epochs": ppo_epochs if method == "ppo" else None,
        "ppo_clip": ppo_clip if method == "ppo" else None,
        "message_passing": bool(message_passing),
        "trial_history": bool(use_trial_history),
        "contract_features": use_contract_features,
        "checkpoint_loaded_for_frozen_evaluation": str(checkpoint) if checkpoint else None,
        "native_execution_authorized": total_authorized_calls == total,
        "source_only_plan": True,
        "physical_fpga_measurements": False,
        "cached_or_surrogate_hls_reward": False,
    }


def _revalidate_campaign_plan(tasks, plan, *, authorized_calls, checkpoint):
    """Rebuild the canonical schedule and constraints before execution/replay."""
    if type(authorized_calls) is not int:
        raise ValueError("Exact integer native Vitis budget required")
    canonical = campaign_plan(
        tasks=tasks, split=plan["split"], method=plan["method"],
        episodes=plan["episodes"],
        calls_per_episode=plan["original_vitis_calls_per_episode"],
        total_authorized_calls=authorized_calls, seed=plan["seed"],
        evaluation=plan["evaluation"], checkpoint=checkpoint,
        hidden=plan["hidden"], ppo_epochs=plan["ppo_epochs"] or 3,
        ppo_clip=plan["ppo_clip"] or .2,
        message_passing=plan["message_passing"],
        use_trial_history=plan["trial_history"], use_contract_features=plan["contract_features"],
        network_regime=plan["network_regime"],
        clock_regime=plan["clock_regime"],
        reward_mode=plan["reward_mode"],
        reward_reference_ns=plan["reward_reference_ns"],
    )
    for key, value in canonical.items():
        if key not in ("source_only_plan", "native_execution_authorized"):
            if key not in plan or plan[key] != value:
                raise ValueError(f"Noncanonical campaign plan field: {key}")
    return canonical


def _validate_frozen_checkpoint(manifest, *, plan, schedule, source_rev):
    """Check declared training provenance, including separate task manifests.

    This checks provenance consistency, not a replay of optimizer dynamics.
    Both exact model bytes and structure fingerprints must be disjoint for heldout evaluation.
    """
    if (manifest.get("campaign_source_sha") != source_rev
            or manifest.get("algorithm") != plan["method"]
            or manifest.get("trained_on_original_vitis_hls") is not True
            or type(manifest.get("online_updates")) is not int
            or manifest["online_updates"] <= 0):
        raise ValueError("Frozen checkpoint source, algorithm or training provenance mismatch")
    records = manifest.get("task_manifest_provenance")
    if not isinstance(records, list) or not records:
        raise ValueError("Frozen checkpoint lacks original training task provenance")
    training_hashes = set()
    for item in records:
        if not isinstance(item, dict) or item.get("split") not in SPLITS:
            raise ValueError("Malformed frozen checkpoint task provenance")
        digest = item.get("onnx_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Malformed frozen checkpoint ONNX fingerprint")
        if item["split"] == "train":
            training_hashes.add(digest)
    if not training_hashes:
        raise ValueError("Frozen checkpoint lacks declared training networks")
    if plan["split"] in ("validation", "test") and any(
            t.onnx_sha256 in training_hashes for t in schedule):
        raise ValueError("Frozen checkpoint training ONNX overlaps heldout evaluation")
    graph_by_task = manifest.get("training_graph_sha256_by_task")
    train_ids = {row["id"] for row in records if row["split"] == "train"}
    if (not isinstance(graph_by_task, dict) or set(graph_by_task) != train_ids
            or any(not isinstance(d, str) or re.fullmatch(r"[0-9a-f]{64}", d) is None
                   for d in graph_by_task.values())):
        raise ValueError("Frozen checkpoint lacks complete structural training provenance")
    if plan["split"] in ("validation", "test"):
        exposed = set(graph_by_task.values())
        if any(onnx_structure_sha256(t.onnx) in exposed for t in schedule):
            raise ValueError("Frozen checkpoint graph structure overlaps heldout evaluation")
    if (plan["clock_regime"] == "search"
            and manifest.get("clock_regime", "search") != "search"):
        raise ValueError("Cannot run clock search using a policy trained without the Beta clock head")
    # Legacy latency plans used best_improvement without explicit objective
    # metadata. Frequency studies never inherit those defaults as evidence.
    plan_mode = plan.get("reward_mode", "best_improvement")
    checkpoint_mode = manifest.get("reward_mode", "best_improvement")
    if "dense_frequency" in (plan_mode, checkpoint_mode):
        reference = plan.get("reward_reference_ns")
        if (plan_mode != checkpoint_mode
                or type(reference) not in (int, float)
                or not isfinite(reference) or reference <= 0
                or type(manifest.get("reward_reference_ns")) not in (int, float)
                or manifest["reward_reference_ns"] != reference):
            raise ValueError("Frequency evaluation requires matched original objective checkpoint")


def _load_task(task: HardwareTask):
    if (_file_hash(task.onnx) != task.onnx_sha256
            or _file_hash(task.samples) != task.samples_sha256):
        raise ValueError("Original ONNX or samples changed after task manifest validation")
    if task.trained_mnist_directory is not None:
        from .hardware_trained_assets import verify_asset_task
        if verify_asset_task(task.trained_mnist_directory, task.onnx, task.samples) != (task.trained_mnist_kind, task.trained_mnist_asset_sha256):
            raise ValueError("Original trained application provenance changed after task registration")
    model = load_onnx(str(task.onnx))
    samples = np.load(_regular_file(task.samples), allow_pickle=False)
    if (_file_hash(task.onnx) != task.onnx_sha256
            or _file_hash(task.samples) != task.samples_sha256):
        raise ValueError("Original task inputs changed while loading")
    return model, samples


def _environment(task: HardwareTask, *, root: Path,
                 calls_per_episode: int, native: bool,
                 vitis: str, timeout: int,
                 clock_regime: str = "search",
                 reward_mode: str = "best_improvement",
                 reward_reference_ns: float = DEFAULT_HARDWARE_REFERENCE_NS):
    model, samples = _load_task(task)
    return GymHardwareNativeEnv(
        model, samples, root,
        part=task.part, resource_caps=task.resource_caps,
        max_absolute_error=task.max_absolute_error,
        initial_clock_ns=task.initial_clock_ns,
        fixed_clock_ns=(task.initial_clock_ns if clock_regime in ("fixed", "task_fixed") else None),
        max_parallel_units=task.max_parallel_units,
        max_vitis_calls=calls_per_episode,
        reward_mode=reward_mode,
        reward_reference_ns=reward_reference_ns,
        execute_native=native,
        vitis_executable=vitis,
        timeout_seconds=timeout,
    )


def _source_package_preflight(state, samples, destination):
    """Build the exact vendor input package, without executing any vendor tool."""
    from ..infrastructure import hardware_native
    from fpgai_research.toolchains.vitis_hls import package
    artifact = compile_state(state)
    source = hardware_native.planned_case(state, samples)
    manifest = package.write_vitis_package(
        str(destination), state.model, artifact.emission, samples,
        part=state.part, clock_ns=state.clock_ns,
        tolerance=state.max_absolute_error,
        clock_uncertainty_ns=source["explicit_clock_uncertainty_ns"],
    )
    hashes = {
        "cpp_sha256": _file_hash(destination / "model.cpp"),
        "testbench_sha256": _file_hash(destination / "tb.cpp"),
        "tcl_sha256": _file_hash(destination / "run_hls.tcl"),
    }
    if (hashes["cpp_sha256"] != source["cpp_sha256"]
            or hashes["testbench_sha256"] != manifest["testbench_sha256"]
            or manifest["functional_sha256"] != state.functional_sha256
            or manifest["part"] != state.part
            or manifest["clock_ns"] != state.clock_ns
            or manifest["csim_sample_count"] != len(samples)):
        raise ValueError("Source-only native package differs from the original compiler/task contract")
    return {"state_sha256": state.state_sha256, **hashes,
            "evidence": "E1-source-ready-for-vitis", "native_vitis_calls": 0}


def source_preflight(tasks, *, clock_regime, reward_mode, reward_reference_ns,
                     calls_per_episode, policy_plans=()):
    """Check actual source compiler, Gym spaces and at least one novel action.

    Temporary paths are never used for vendor execution or original cases.
    A successful preflight establishes source viability, not HLS feasibility.
    """
    from tempfile import TemporaryDirectory
    from ..runtime_contract import verify_local_compiler_package
    from ..infrastructure import hardware_native
    from fpgai_research.toolchains.vitis_hls import package
    from fpgai_research.validation.host import validate_host
    from fpgai_research.validation.ranges import FixedFormat, audit_ranges
    binding = verify_local_compiler_package()
    if hardware_native.write_vitis_package is not package.write_vitis_package:
        raise RuntimeError("Hardware native writer is not bound to current compiler source")
    checks = []
    # Check every unique method/representation configuration, without
    # loading a trained checkpoint or doing any optimization. These are
    # fresh seeded policies, not evidence that a learned policy succeeds.
    configs = {}
    for plan in policy_plans:
        key = (plan["method"], plan["hidden"], plan["message_passing"], plan["trial_history"],
               plan["ppo_epochs"], plan["ppo_clip"], plan["contract_features"])
        # One representative seed per identical representation/algorithm.
        # Record the actual chosen seed instead of implying every seed
        # received independent source-policy proposal coverage.
        if key not in configs or plan["seed"] < configs[key]["seed"]:
            configs[key] = plan
    from ..agents.hardware_agent import torch
    with TemporaryDirectory(prefix="fpgai-rl-source-preflight-") as directory:
        root = Path(directory)
        for task in tasks:
            env = _environment(
                task, root=root / task.id, calls_per_episode=calls_per_episode,
                native=False, vitis="DO_NOT_INVOKE_VITIS", timeout=1,
                clock_regime=clock_regime, reward_mode=reward_mode,
                reward_reference_ns=reward_reference_ns,
            )
            try:
                obs, info = env.reset(seed=0)
                if not env.observation_space.contains(obs):
                    raise ValueError(f"{task.id}: observation violates declared Gym space")
                allowed = [int(i) for i in np.flatnonzero(obs["action_mask"])]
                if not allowed:
                    raise ValueError(f"{task.id}: no source-legal actions")
                # Prefer actual architecture edits; clock-only is a fallback.
                index = next((i for i in allowed if i != 0), allowed[0])
                period = task.initial_clock_ns
                if index == 0:
                    period = 32. if period != 32. else 2.
                state = env.preview_action((index, period))
                packages = {}
                def package_check(candidate):
                    digest = candidate.state_sha256
                    if digest not in packages:
                        packages[digest] = _source_package_preflight(
                            candidate, env.samples, root / "packages" / task.id / digest)
                    return packages[digest]
                package_check(env.initial)
                package_check(state)
                # GCC host-float verifies generated source/NumPy agreement
                # on the first original sample, not ap_fixed or native timing.
                artifact = compile_state(env.initial)
                host = validate_host(env.initial.model, artifact.emission, env.samples[0])
                if host.get("accepted") is not True:
                    raise ValueError(f"{task.id}: initial generated host-float source fails numerical reference")
                req = env.initial.requests[0]
                numeric = audit_ranges(
                    env.initial.model, env.samples, (FixedFormat(req.precision_bits, req.integer_bits),))
                policy_checks = []
                for key, plan in configs.items():
                    agent = create_hardware_method(
                        plan["method"], seed=plan["seed"], hidden=plan["hidden"],
                        ppo_epochs=plan["ppo_epochs"] or 3, ppo_clip=plan["ppo_clip"] or .2,
                        message_passing=plan["message_passing"],
                        use_trial_history=plan["trial_history"], use_contract_features=plan["contract_features"],
                    )
                    if isinstance(agent, RandomHardwarePolicy):
                        action, tape, _, candidate, rejected = _choose_admitted_action(
                            agent, env, obs, train=False, stochastic_evaluation=False)
                    else:
                        with torch.no_grad():
                            action, tape, _, candidate, rejected = _choose_admitted_action(
                                agent, env, obs, train=False, stochastic_evaluation=True)
                    if tape is not None or agent.updates != 0 or candidate.state_sha256 == info["state_sha256"]:
                        raise RuntimeError("Source preflight unexpectedly trained or selected a no-op")
                    package_check(candidate)
                    policy_checks.append({
                        "method": key[0], "representative_seed": plan["seed"], "message_passing": key[2],
                        "trial_history": key[3], "contract_features": key[6], "action_index": int(action[0]),
                        "clock_ns": float(action[1]), "source_state_sha256": candidate.state_sha256,
                        "rejected_source_proposals": rejected,
                    })
                walk = source_novel_walk(env.initial, steps=calls_per_episode, max_actions=MAX_ACTIONS-1)
                warm_preflight=None
                if clock_regime=="search" and reward_mode=="dense_latency":
                    from ..evaluation.hardware_warm_start import (source_initialize, sampled_source_initialize, random_source_pool,
                        MACRO_VARIANTS, macro_representation)
                    from ..evaluation.hardware_initializer_termination import termination_summary
                    from ..environments.hardware_space import COMPUTE_KINDS
                    representative=next((p for p in configs.values() if p["method"]=="ppo" and
                        p["message_passing"] and p["trial_history"] and p["contract_features"]),None)
                    if representative is not None:
                        with torch.random.fork_rng(devices=[]):
                            depth=min(32,max(4,2*sum(op.kind in COMPUTE_KINDS for op in env.initial.model.operators)))
                            variant_checks=[]
                            for variant in MACRO_VARIANTS:
                                warm_agent=create_hardware_method("ppo",seed=representative["seed"],hidden=representative["hidden"],
                                    ppo_epochs=representative["ppo_epochs"] or 3,ppo_clip=representative["ppo_clip"] or .2,
                                    **macro_representation(representative,variant))
                                digest=_policy_digest(warm_agent)
                                fresh,_=env.reset(seed=representative["seed"])
                                greedy,greedy_trace=source_initialize(env,warm_agent,fresh,edits=depth,allow_stop=True)
                                package_check(greedy)
                                fresh,_=env.reset(seed=representative["seed"])
                                with torch.no_grad():
                                    sampled,sampled_trace,tape=sampled_source_initialize(env,warm_agent,fresh,edits=depth,allow_stop=True)
                                package_check(sampled)
                                greedy_summary=termination_summary(greedy_trace,depth,require_complete=False)
                                sampled_summary=termination_summary(sampled_trace,depth,require_complete=True)
                                if (not bool(torch.isfinite(tape.log_probability)) or
                                    _policy_digest(warm_agent)!=digest or warm_agent.updates!=0 or env.calls or env.history):
                                    raise RuntimeError("Warm-start preflight violated source-only macro contract")
                                variant_checks.append({"variant":variant,"initial_policy_sha256":digest,
                                    "greedy_state_sha256":greedy.state_sha256,"greedy_termination":greedy_summary,
                                    "sampled_state_sha256":sampled.state_sha256,"sampled_termination":sampled_summary,
                                    "native_vitis_calls":0,"policy_updates":0})
                            if len({v["initial_policy_sha256"] for v in variant_checks})!=1:
                                raise RuntimeError("Macro ablations do not share identical initial tensors")
                            fresh,_=env.reset(seed=representative["seed"])
                            from ..evaluation.hardware_preflight_receipt import SOURCE_POOL_SIZE,source_pool_seed
                            pool_seed=source_pool_seed(representative["seed"],task.id)
                            pool=random_source_pool(env,edits=depth,seed=pool_seed,pool_size=SOURCE_POOL_SIZE)
                            for candidate,_,_ in pool:package_check(candidate)
                            if len(pool)!=SOURCE_POOL_SIZE or env.calls or env.history:
                                raise RuntimeError("Random source pool preflight consumed native feedback")
                            warm_preflight={"representative_seed":representative["seed"],"max_source_edits":depth,
                                "macro_representation_variants":variant_checks,
                                "source_pool_preflight_size":len(pool),"source_pool_seed":pool_seed,
                                "source_pool_state_sha256":[candidate.state_sha256 for candidate,_,_ in pool],
                                "native_vitis_calls":0,"policy_updates":0}
                checks.append({
                    "task_id": task.id, "source_actions": len(allowed),
                    "source_only_novel_walk": walk,
                    "source_only_warm_start": warm_preflight,
                    "fresh_policy_proposals": policy_checks,
                    "source_packages": list(packages.values()),
                    "initial_host_float_check": host,
                    "initial_reference_range_formats": numeric["formats"],
                    "initial_state_sha256": info["state_sha256"],
                    "preview_state_sha256": state.state_sha256,
                    "onnx_sha256": task.onnx_sha256,
                    "samples_sha256": task.samples_sha256,
                    "native_vitis_calls": 0,
                })
                if env.calls != 0 or (root / task.id).exists():
                    raise RuntimeError("Source preflight unexpectedly allocated a native case")
            finally:
                env.close()
    return {"status": "SOURCE_PREFLIGHT_PASSED_NOT_NATIVE_QUALIFIED",
            "compiler_binding": binding, "tasks": checks, "native_vitis_calls": 0,
            "policy_proposal_coverage":"lowest_registered_seed_per_method_and_representation",
            "source_walk_scope":"one_architecture_only_path_per_task_not_policy_guarantee"}


def _trial_record(episode: int, step: int, task: HardwareTask, *,
                  source_action: HardwareEdit | None,
                  action, reward, info, gradient, method: str,
                  rejected_source_proposals: int = 0):
    """Store the pre-step compiler action, never the next state's offer."""
    audit = info["original_vitis_audit"]
    chosen = source_action
    return {
        "schema": "fpgai-research/hardware-rl-trial/v1",
        "episode": episode, "step": step, "task_id": task.id,
        "method": method, "source_action_index": action[0],
        "source_action": asdict(chosen) if chosen else None,
        "rejected_source_proposals_before_native": rejected_source_proposals,
        "requested_clock_ns": action[1],
        "native_state_sha256": info["state_sha256"],
        "native_case": info["native_case"],
        "qualified": info["qualified"], "reward": reward,
        "best_qualified_latency_ns": info["best_hls_estimated_latency_ns"],
        "qualified_latency_ns": audit["hls_estimated_latency_ns"],
        "original_audit": original_hls_diagnostics(audit),
        "gradient": gradient,
    }


def _choose_admitted_action(agent, environment, observation, *,
                           train: bool, stochastic_evaluation: bool,
                           max_source_proposals: int = 64):
    """Reject no-op/visited complete states before an original Vitis call.

    Only an accepted original policy sample enters the learning trajectory.
    These are acceptance-conditioned samples; proposal rejections are logged
    and must be disclosed in any scientific policy comparison. Frozen
    deterministic evaluation never silently changes its policy.
    """
    if (type(max_source_proposals) is not int
            or not 1 <= max_source_proposals <= 256):
        raise ValueError("Bounded source-only proposal budget required")
    rejected = 0
    rejected_tapes = []
    deterministic = (not train and not stochastic_evaluation
                     and not isinstance(agent, RandomHardwarePolicy))
    ranked = iter(agent.ranked_frozen_actions(observation)) if deterministic else None
    for _ in range(max_source_proposals):
        if deterministic:
            try:
                action, tape = next(ranked), None
            except StopIteration:
                break
        elif isinstance(agent, RandomHardwarePolicy):
            action, tape = agent.choose(observation), None
        else:
            action, tape = agent.choose(
                observation, training=train,
                sample=(train or stochastic_evaluation),
            )
        try:
            admitted = environment.preview_action(action)
        except ValueError as exc:
            reason = str(exc)
            if not (reason.startswith("No-op architecture-clock")
                    or reason.startswith("Repeated complete hardware state")):
                raise
            rejected += 1
            if isinstance(agent, AdaptiveHardwareSearch):
                agent.reject_proposal(action)
            if train:
                if tape is None:
                    raise RuntimeError("Trainable rejected proposal lacks original policy tape")
                rejected_tapes.append(tape)
            continue
        if train and rejected_tapes:
            if tape is None:
                raise RuntimeError("Accepted proposal lacks original policy tape")
            # Rejection sampling is a random-length trajectory. Its exact
            # likelihood is the PRODUCT of rejected and accepted original
            # draws. The sum of their log probabilities is the unbiased
            # score-function estimator for the accepted HLS reward.
            # Rejected proposals have no fabricated HLS rewards/labels.
            tape = replace(
                tape,
                log_probability=(tape.log_probability + sum(
                    (t.log_probability for t in rejected_tapes), 0
                )),
                entropy=(tape.entropy + sum(
                    (t.entropy for t in rejected_tapes), 0
                )),
                rejected_proposal_tapes=tuple(rejected_tapes),
            )
        return action, tape, environment.offers[action[0]], admitted, rejected
    raise RuntimeError(
        f"No novel source-backed proposal after {max_source_proposals} "
        "source-only attempts; no Vitis call made"
    )


def _assert_boundary_inventory(root, completed, calls_per_episode, *, trained):
    """Refuse orphaned attempts or uncommitted checkpoint artifacts.

    Only completed episode boundaries can continue; no file is removed or
    repaired by this function. Native files inside an audited case are left
    to the original native auditor.
    """
    expected = {f"episode_{i:06d}" for i in range(completed)}

    def entries(path):
        if not path.exists() and not path.is_symlink():
            return {}
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Unsafe campaign directory: {path}")
        return {p.name: p for p in path.iterdir()}

    outer = entries(root / "episodes")
    if set(outer) != expected:
        raise ValueError("Unjournaled or missing native episode; cannot continue at boundary")
    for episode in outer.values():
        inner = entries(episode)
        if set(inner) != {"episode_000000"}:
            raise ValueError("Unexpected original episode inventory")
        case_files = entries(inner["episode_000000"])
        names = {f"case_{j:04d}" for j in range(calls_per_episode)}
        receipts = {f"step_{j:04d}.json" for j in range(calls_per_episode)}
        if set(case_files) != names | receipts:
            raise ValueError("Unjournaled or missing native case/step receipt")
        if any(case_files[n].is_symlink() or not case_files[n].is_dir() for n in names):
            raise ValueError("Unsafe original native case directory")
        for n in receipts:
            _regular_file(case_files[n])
    for name in ("checkpoints", "training_state"):
        snapshots = entries(root / name)
        if set(snapshots) != (expected if trained else set()):
            raise ValueError("Unjournaled or missing original checkpoint directory")
        if any(p.is_symlink() or not p.is_dir() for p in snapshots.values()):
            raise ValueError("Unsafe original checkpoint directory")


def _boundary_progress(root, plan, *, tasks):
    if (root / "summary.json").exists() or (root / "summary.json").is_symlink():
        raise ValueError("Completed campaign cannot be resumed")
    verdict = audit_campaign(root=root, tasks=tasks, allow_incomplete=True)
    records = _read_jsonl(root / "episodes.jsonl")
    count = len(records)
    calls = plan["original_vitis_calls_per_episode"]
    if count < 1 or count > plan["episodes"]:
        raise ValueError("Resume requires at least one completed audited episode")
    if verdict["original_native_cases_replayed"] != count * calls:
        raise ValueError("Interrupted mid-episode; preserve original cases; boundary resume refused")
    trained = not plan["evaluation"] and plan["method"] not in NO_CHECKPOINT_METHODS
    _assert_boundary_inventory(root, count, calls, trained=trained)
    return count, verdict["original_native_cases_replayed"], verdict["qualified_cases"]


def run_campaign(*, tasks, plan: dict, output_root: str | Path,
                 authorized_calls: int, checkpoint: str | None,
                 vitis: str, timeout: int, stochastic_evaluation: bool,
                 resume: bool = False, stop_after_episodes: int | None = None):
    """Exclusive foreground run; explicit segment authorization, no implicit retries."""
    from fcntl import flock, LOCK_EX, LOCK_NB, LOCK_UN
    _revalidate_campaign_plan(
        tasks, plan, authorized_calls=plan["planned_max_original_vitis_calls"],
        checkpoint=checkpoint,
    )
    if type(resume) is not bool:
        raise ValueError("Explicit Boolean resume required")
    if type(authorized_calls) is not int or authorized_calls < 0:
        raise ValueError("Exact nonnegative integer segment authorization required")
    if stop_after_episodes is not None and (
            type(stop_after_episodes) is not int or stop_after_episodes < 1):
        raise ValueError("Positive completed-episode segment size required")
    root = Path(output_root).expanduser().absolute()
    if root.is_symlink():
        raise ValueError("Campaign root cannot be symlinked")
    # Keep path spelling for legacy direct campaign callers/step receipts.
    lock_root = root.parent.resolve(strict=False)
    lock_root.mkdir(parents=True, exist_ok=True)
    lock = lock_root / f".{root.name}.native-campaign.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            flock(fd, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another native runner owns this campaign") from exc
        return _run_campaign_locked(
            tasks=tasks, plan=plan, output_root=root,
            authorized_calls=authorized_calls, checkpoint=checkpoint, vitis=vitis,
            timeout=timeout, stochastic_evaluation=stochastic_evaluation,
            resume=resume, stop_after_episodes=stop_after_episodes,
        )
    finally:
        flock(fd, LOCK_UN)
        os.close(fd)


def _run_campaign_locked(*, tasks, plan, output_root, authorized_calls,
                         checkpoint, vitis, timeout, stochastic_evaluation,
                         resume, stop_after_episodes):
    # The complete campaign budget is preregistered; each foreground segment
    # authorizes only its exact additional native invocations.
    if not resume:
        expected_episodes = min(plan["episodes"], stop_after_episodes or plan["episodes"])
        if authorized_calls != expected_episodes * plan["original_vitis_calls_per_episode"]:
            raise ValueError("Exact authorized segment native-call budget required")
    if type(stochastic_evaluation) is not bool:
        raise ValueError("Explicit Boolean stochastic evaluation mode required")
    if stochastic_evaluation and not plan["evaluation"]:
        raise ValueError("Stochastic evaluation flag requires frozen evaluation")
    if type(timeout) is not int or not 1 <= timeout <= 172800:
        raise ValueError("Native Vitis timeout outside allowed range")
    # Explicit provenance; no dirty *tracked* source is allowed. Untracked
    # private build products can remain, but are never silently committed.
    source_rev = _source_revision()
    root = Path(output_root).expanduser()
    if root.is_symlink():
        raise ValueError("Native campaign root cannot be symlinked")
    if not resume and root.exists():
        raise FileExistsError("Create-only native campaign root already exists")
    if resume and not root.is_dir():
        raise ValueError("Existing native campaign required for resume")
    schedule = episode_schedule(
        tasks, split=plan["split"], episodes=plan["episodes"], seed=plan["seed"]
    )
    # Preflight every distinct network *before* allocating original cases.
    # All setup is source-only and cannot invoke the Vitis runner.
    for task in {v.id: v for v in schedule}.values():
        _environment(
            task, root=root / "preflight" / task.id,
            calls_per_episode=plan["original_vitis_calls_per_episode"],
            native=False, vitis=vitis, timeout=timeout,
            clock_regime=plan.get("clock_regime", "search"),
            reward_mode=plan.get("reward_mode", "best_improvement"),
            reward_reference_ns=plan.get(
                "reward_reference_ns", DEFAULT_HARDWARE_REFERENCE_NS
            ),
        )
    agent = create_hardware_method(
        plan["method"], seed=plan["seed"], hidden=plan["hidden"],
        ppo_epochs=plan["ppo_epochs"] or 3, ppo_clip=plan["ppo_clip"] or .2,
        message_passing=plan["message_passing"],
        use_trial_history=plan["trial_history"], use_contract_features=plan["contract_features"],
    )
    initial_policy_sha256 = _policy_digest(agent)
    training_graphs = ({t.id: onnx_structure_sha256(t.onnx) for t in tasks if t.split == "train"}
                       if not plan["evaluation"] and plan["method"] not in NO_CHECKPOINT_METHODS else None)
    checkpoint_manifest = None
    if checkpoint is not None:
        checkpoint_manifest = agent.load_private(
            checkpoint, load_optimizer=False
        )
        _validate_frozen_checkpoint(
            checkpoint_manifest, plan=plan, schedule=schedule, source_rev=source_rev,
        )
    frozen_policy_sha256 = _policy_digest(agent) if plan["evaluation"] else None
    if checkpoint_manifest is not None and checkpoint_manifest.get("initial_policy_sha256") != initial_policy_sha256:
        raise ValueError("Frozen checkpoint does not match registered policy initialization")
    metadata = {
        **plan, "source_only_plan": False, "native_execution_authorized": True,
        "runtime_identity": _runtime_identity(),
        "initial_policy_sha256": initial_policy_sha256,
        "frozen_policy_sha256": frozen_policy_sha256,
        "source_revision_sha": source_rev, "original_cases_private": True,
        "task_definitions": [task.metadata() for task in tasks],
        "training_checkpoint_resume_supported": True,
        "resume_policy": "explicit_audited_completed_episode_boundary_only",
        "episode_rng_policy": "continuous_training_torch_rng_independent_evaluation_episode_seed",
        "vitis_executable": vitis,
        "vitis_timeout_seconds": timeout,
        "stochastic_evaluation": stochastic_evaluation,
        "frozen_checkpoint_manifest": checkpoint_manifest,
        "checkpoint_training_reward_mode": (
            checkpoint_manifest.get("reward_mode", "best_improvement")
            if checkpoint_manifest is not None else None
        ),
        "checkpoint_training_reward_reference_ns": (
            checkpoint_manifest.get("reward_reference_ns", DEFAULT_HARDWARE_REFERENCE_NS)
            if checkpoint_manifest is not None else None
        ),
        "checkpoint_training_network_regime": (
            checkpoint_manifest.get("network_regime")
            if checkpoint_manifest is not None else None
        ),
        "checkpoint_training_clock_regime": (
            checkpoint_manifest.get("clock_regime", "search")
            if checkpoint_manifest is not None else None
        ),
        "independent_campaign_audit_completed": False,
    }
    journal = root / "trials.jsonl"
    episode_journal = root / "episodes.jsonl"
    total_calls = 0
    qualified_calls = 0
    start = 0
    if resume:
        original = json.loads(_regular_file(root / "campaign.json").read_text())
        if original != metadata:
            raise ValueError("Resume source, plan, input, tool or checkpoint provenance changed")
        start, total_calls, qualified_calls = _boundary_progress(root, plan, tasks=tasks)
        if not plan["evaluation"] and plan["method"] not in NO_CHECKPOINT_METHODS:
            last = root / "training_state" / f"episode_{start-1:06d}"
            restored = load_training_state(
                agent, last, method=plan["method"], source_revision_sha=source_rev,
            )
            previous_policy = root / "checkpoints" / f"episode_{start-1:06d}"
            with np.load(_regular_file(previous_policy / "shared_hardware_gnn.npz"),
                         allow_pickle=False) as tensors:
                state = agent.policy.state_dict()
                if set(tensors.files) != set(state) or any(
                    not np.array_equal(tensors[k], v.detach().cpu().numpy())
                    for k, v in state.items()
                ):
                    raise ValueError("Training snapshot and original evaluation policy disagree")
            if restored["metadata"]["episode"] != start-1:
                raise ValueError("Training snapshot episode differs from audited boundary")
    stop = min(len(schedule), start + (stop_after_episodes or len(schedule)))
    if authorized_calls != (stop-start) * plan["original_vitis_calls_per_episode"]:
        raise ValueError("Exact authorized additional native-call budget required")
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
        _write_json_new(root / "campaign.json", metadata)
    call_ceiling = total_calls + authorized_calls
    for i in range(start, stop):
        task = schedule[i]
        environment = _environment(
            task, root=root / "episodes" / f"episode_{i:06d}",
            calls_per_episode=plan["original_vitis_calls_per_episode"],
            native=True, vitis=vitis, timeout=timeout,
            clock_regime=plan.get("clock_regime", "search"),
            reward_mode=plan.get("reward_mode", "best_improvement"),
            reward_reference_ns=plan.get(
                "reward_reference_ns", DEFAULT_HARDWARE_REFERENCE_NS
            ),
        )
        observation, info = environment.reset(seed=plan["seed"] + i)
        episode_initial_sha = info["state_sha256"]
        if isinstance(agent, RandomHardwarePolicy):
            agent.rng = np.random.default_rng(np.random.SeedSequence([plan["seed"], i]))
            if isinstance(agent, AdaptiveHardwareSearch):
                agent.reset_episode()
        elif plan["evaluation"]:
            # Freeze parameters, and give every heldout episode its own
            # reproducible stream independent of the preceding tasks.
            from ..agents.hardware_agent import torch
            torch.manual_seed(plan["seed"] + i)
        rewards = []
        best = None
        gradient_receipt = None
        for step in range(plan["original_vitis_calls_per_episode"]):
            train = not plan["evaluation"] and plan["method"] not in BASELINE_METHODS
            (action, tape, source_action, admitted, rejected_proposals) = (
                _choose_admitted_action(
                    agent, environment, observation, train=train,
                    stochastic_evaluation=stochastic_evaluation,
                )
            )
            if total_calls >= call_ceiling:
                raise RuntimeError("Native Vitis segment call authorization exceeded")
            # Gym.step() rebuilds the action catalog for the NEXT state,
            # so the exact pre-step offer was captured above.
            observation, reward, terminated, truncated, info = environment.step(action)
            total_calls += 1
            if admitted.state_sha256 != info["state_sha256"]:
                raise RuntimeError("Preflight source state and original HLS receipt disagree")
            if train:
                if not isinstance(agent, HardwareEpisodicTrainer):
                    raise RuntimeError("Trainable campaign policy must buffer complete audited episodes")
                gradient_receipt = agent.observe(tape, reward, info=info, env=environment)
            else:
                gradient_receipt = None
                if isinstance(agent, AdaptiveHardwareSearch):
                    agent.observe_native(action, reward, info=info, env=environment)
            _append_jsonl(journal, _trial_record(
                i, step, task, source_action=source_action, action=action,
                reward=reward, info=info, gradient=gradient_receipt,
                method=plan["method"],
                rejected_source_proposals=rejected_proposals,
            ))
            rewards.append(reward)
            qualified_calls += int(info["qualified"])
            best = info["best_hls_estimated_latency_ns"]
            if train:
                print(json.dumps({"event":"training_step", "job":str(root),
                    "method":plan["method"], "seed":plan["seed"], "task_id":task.id,
                    "episode":i+1, "step":step+1, "native_calls":total_calls,
                    "reward_mode":metadata["reward_mode"],
                    "reward_reference_ns":metadata["reward_reference_ns"],
                    "reward":reward, "episode_return_so_far":sum(rewards),
                    "qualified":info["qualified"], "best_qualified_latency_ns":best,
                    "requested_clock_ns":action[1], "optimizer_updates":agent.updates},
                    sort_keys=True,allow_nan=False),file=sys.stderr,flush=True)
            if terminated or truncated:
                if step != plan["original_vitis_calls_per_episode"] - 1:
                    raise RuntimeError(
                        "Incomplete native episode: retain cases, do not publish as completed"
                    )
                break
        if len(rewards) != plan["original_vitis_calls_per_episode"]:
            raise RuntimeError("Native episode did not finish full budget")
        if (not plan["evaluation"]
                and isinstance(agent, HardwareEpisodicTrainer)):
            gradient_receipt = agent.finish_episode(complete=True)
        if plan["evaluation"] and _policy_digest(agent) != frozen_policy_sha256:
            raise RuntimeError("Frozen evaluation changed policy tensors")
        export = None
        optimizer_snapshot = None
        checkpoint_hashes = None
        if (not plan["evaluation"]
                and not isinstance(agent, RandomHardwarePolicy)):
            provenance = {
                "campaign_source_sha": source_rev,
                "task_id": task.id,
                "episode": i,
                "algorithm": plan["method"],
                "task_manifest_provenance": [x.metadata() for x in tasks],
                "training_graph_sha256_by_task": training_graphs,
                "initial_policy_sha256": initial_policy_sha256,
                "runtime_identity": metadata["runtime_identity"],
                "learning_mode": "online_original_hls",
                "reward_mode": plan.get("reward_mode", "best_improvement"),
                "reward_reference_ns": plan.get(
                    "reward_reference_ns", DEFAULT_HARDWARE_REFERENCE_NS
                ),
                "network_regime": plan.get("network_regime", "auto"),
                "clock_regime": plan.get("clock_regime", "search"),
                "fixed_clock_ns": plan.get("fixed_clock_ns"),
            }
            export = (root / "checkpoints" / f"episode_{i:06d}")
            agent.save_private(export, provenance)
            optimizer_snapshot = (
                root / "training_state" / f"episode_{i:06d}"
            )
            save_training_state(
                agent, optimizer_snapshot,
                method=plan["method"],
                source_revision_sha=source_rev,
                metadata=provenance,
            )
            checkpoint_hashes = {
                "policy_manifest_sha256": _file_hash(export / "manifest.json"),
                "policy_weights_sha256": _file_hash(export / "shared_hardware_gnn.npz"),
                "training_manifest_sha256": _file_hash(optimizer_snapshot / "manifest.json"),
                "training_tensors_sha256": _file_hash(optimizer_snapshot / "training_tensors.npz"),
            }
        _append_jsonl(episode_journal, {
            "schema": "fpgai-research/hardware-rl-episode/v1",
            "episode": i, "task_id": task.id,
            "initial_state_sha256": episode_initial_sha,
            "native_calls": len(rewards),
            "qualified_calls": sum(
                bool(t["audit"]["qualified"]) for t in environment.history
            ),
            "best_qualified_latency_ns": best,
            "no_feasible_design_censored": best is None,
            "reward_sum": float(sum(rewards)),
            "gradient_receipt": (
                gradient_receipt if isinstance(agent, HardwareEpisodicTrainer)
                else None
            ),
            "evaluation_only_checkpoint": str(export) if export else None,
            "full_optimizer_rng_snapshot": (
                str(optimizer_snapshot) if optimizer_snapshot else None
            ),
            "automatic_resume_authorized": False,
            "checkpoint_hashes": checkpoint_hashes,
        })
        print(json.dumps({
            "completed_episode": i + 1, "of": len(schedule),
            "task_id": task.id, "native_calls": total_calls,
            "best_qualified_latency_ns": best,
            "qualified_calls_so_far": qualified_calls,
            "method":plan["method"], "seed":plan["seed"], "split":plan["split"],
            "reward_mode":metadata["reward_mode"], "reward_reference_ns":metadata["reward_reference_ns"],
            "episode_return":float(sum(rewards)),
            "gradient_receipt":gradient_receipt if train else None,
        }, sort_keys=True,allow_nan=False), flush=True)
    result = {
        "schema": CAMPAIGN_SCHEMA,
        "status": "COMPLETE_PENDING_INDEPENDENT_CAMPAIGN_AUDIT",
        "native_calls": total_calls,
        "qualified_calls": qualified_calls,
        "episodes": len(schedule),
        "method": plan["method"],
        "split": plan["split"],
        "original_case_root": str(root.absolute()),
        "physical_fpga_measurements": False,
        "native_replay_completed": False,
    }
    if stop != len(schedule):
        return {**result, "status": "PAUSED_AT_COMPLETED_EPISODE_BOUNDARY",
                "episodes": stop, "planned_episodes": len(schedule),
                "remaining_native_calls": plan["planned_max_original_vitis_calls"]-total_calls}
    _write_json_new(root / "summary.json", result)
    return result


def _read_jsonl(path: Path):
    with _regular_file(path).open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not all(isinstance(item, dict) for item in records):
        raise ValueError("Invalid campaign JSONL entries")
    return records


def audit_campaign(*, root: str | Path, tasks, allow_incomplete: bool = False):
    """Read-only replay must not perturb the caller\'s CPU policy RNG."""
    from ..agents.hardware_agent import torch
    rng = torch.get_rng_state() if torch is not None else None
    try:
        return _audit_campaign_impl(root=root, tasks=tasks, allow_incomplete=allow_incomplete)
    finally:
        if rng is not None:
            torch.set_rng_state(rng)


def _audit_campaign_impl(*, root: str | Path, tasks, allow_incomplete: bool = False):
    """Independent source+native replay of every recorded case, ZERO Vitis calls.

    This does not replay policy optimizer dynamics (eval-only checkpoints).
    Incomplete/corrupt campaigns are never mislabeled complete.
    """
    directory = Path(root).expanduser().absolute()
    metadata = json.loads(_regular_file(directory / "campaign.json").read_text())
    if metadata.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError("Unknown native hardware campaign schema")
    regime_fields = (
        "network_regime", "clock_regime", "fixed_clock_ns",
        "fixed_clock_ns_by_task", "clock_action_bounds_ns",
        "distinct_onnx_model_count", "onnx_graph_sha256_by_task",
        "onnx_operator_family_by_task", "distinct_onnx_operator_family_count",
    )
    if any(field not in metadata for field in regime_fields):
        raise ValueError("New-source native campaign lacks original regime contract")
    if "reward_mode" not in metadata or "reward_reference_ns" not in metadata:
        raise ValueError("New-source native campaign lacks original reward contract")
    contract = hardware_reward_contract(
        mode=metadata.get("reward_mode", "best_improvement"),
        reference_ns=metadata.get("reward_reference_ns", DEFAULT_HARDWARE_REFERENCE_NS),
    )
    if any(metadata.get(key, value) != value for key, value in contract.items()):
        raise ValueError("Campaign reward contract differs from canonical reward profile")
    if metadata.get("source_revision_sha") != _source_revision():
        raise ValueError("Original source revision mismatch: checkout pinned commit to audit")
    if [t.metadata() for t in tasks] != metadata["task_definitions"]:
        raise ValueError("Original task models/samples/constraints changed")
    if (metadata["planned_max_original_vitis_calls"] !=
            metadata["episodes"] * metadata["original_vitis_calls_per_episode"]):
        raise ValueError("Original native-call budget was changed")
    checkpoint = metadata["checkpoint_loaded_for_frozen_evaluation"]
    _revalidate_campaign_plan(
        tasks, metadata,
        authorized_calls=metadata["planned_max_original_vitis_calls"],
        checkpoint=checkpoint,
    )
    if type(metadata.get("stochastic_evaluation")) is not bool:
        raise ValueError("Campaign lacks original evaluation sampling mode")
    if metadata["stochastic_evaluation"] and not metadata["evaluation"]:
        raise ValueError("Invalid campaign evaluation sampling mode")
    task_index = {t.id: t for t in tasks}
    runtime = metadata.get("runtime_identity")
    if not isinstance(runtime, dict) or runtime.get("policy_device") != "cpu":
        raise ValueError("Original campaign lacks numerical runtime identity")
    # Independent replay on the same recorded numerical runtime verifies
    # the deterministic initialization and frozen checkpoint tensors. A
    # different runtime may parse HLS artifacts but cannot certify this study.
    if runtime != _runtime_identity():
        raise ValueError("Original numerical runtime differs from campaign; restore pinned dependencies/thread settings")
    verification_agent = create_hardware_method(
        metadata["method"], seed=metadata["seed"], hidden=metadata["hidden"],
        ppo_epochs=metadata["ppo_epochs"] or 3, ppo_clip=metadata["ppo_clip"] or .2,
        message_passing=metadata["message_passing"], use_trial_history=metadata["trial_history"],
        use_contract_features=metadata["contract_features"])
    initial_digest = _policy_digest(verification_agent)
    if initial_digest != metadata.get("initial_policy_sha256"):
        raise ValueError("Original seeded policy initialization does not reproduce")
    if checkpoint is not None:
        directory_checkpoint = Path(checkpoint)
        manifest = json.loads(_regular_file(directory_checkpoint / "manifest.json").read_text())
        if (manifest != metadata.get("frozen_checkpoint_manifest")
                or _file_hash(directory_checkpoint / "shared_hardware_gnn.npz")
                != manifest.get("weights_sha256")):
            raise ValueError("Original frozen checkpoint manifest or weights changed")
        _validate_frozen_checkpoint(
            manifest, plan=metadata,
            schedule=tuple(task_index[k] for k in metadata["schedule"]),
            source_rev=metadata["source_revision_sha"],
        )
        if manifest.get("initial_policy_sha256") != initial_digest:
            raise ValueError("Original frozen checkpoint initialization differs")
        verification_agent.load_private(checkpoint, load_optimizer=False)
    elif metadata.get("frozen_checkpoint_manifest") is not None:
        raise ValueError("Unexpected frozen checkpoint provenance")
    frozen_digest = _policy_digest(verification_agent) if metadata["evaluation"] else None
    if frozen_digest != metadata.get("frozen_policy_sha256"):
        raise ValueError("Frozen policy tensor digest differs from original evaluation")
    del verification_agent
    validated_regime = validate_experiment_regimes(
        tuple(task_index[k] for k in metadata["schedule"]),
        network_regime=metadata.get("network_regime", "auto"),
        clock_regime=metadata.get("clock_regime", "search"),
    )
    if any(metadata.get(k) != v for k, v in validated_regime.items()
           if k in metadata):
        raise ValueError("Campaign network/clock regime metadata disagrees")
    trials = _read_jsonl(directory / "trials.jsonl")
    episode_records = _read_jsonl(directory / "episodes.jsonl")
    expected = metadata["planned_max_original_vitis_calls"]
    if not allow_incomplete and (
        len(trials) != expected
        or len(episode_records) != metadata["episodes"]
        or not (directory / "summary.json").is_file()
    ):
        raise ValueError("Incomplete native campaign; no completed paper claim")
    count = 0
    qualified = 0
    groups = {}
    calls_per_episode = metadata["original_vitis_calls_per_episode"]
    trained = not metadata["evaluation"] and metadata["method"] not in NO_CHECKPOINT_METHODS
    training_graphs = ({t.id: onnx_structure_sha256(t.onnx) for t in tasks if t.split == "train"}
                       if trained else None)
    for ordinal, t in enumerate(trials):
        if (type(t.get("episode")) is not int or type(t.get("step")) is not int
                or (t["episode"], t["step"]) != divmod(ordinal, calls_per_episode)):
            raise ValueError("Original native trial journal is not a contiguous ordered prefix")
        gradient = t.get("gradient")
        if not trained:
            if gradient is not None:
                raise ValueError("Frozen evaluation/classical control contains a gradient receipt")
        else:
            epochs = metadata["ppo_epochs"] if metadata["method"] == "ppo" else 1
            if (not isinstance(gradient, dict)
                    or gradient.get("schema") != "fpgai-research/hardware-rl-audited-buffer/v1"
                    or gradient.get("algorithm") != metadata["method"]
                    or gradient.get("buffered_steps") != t["step"] + 1
                    or gradient.get("qualified") is not t["qualified"]
                    or gradient.get("gradient_updates") != t["episode"] * epochs):
                raise ValueError("Original episodic policy buffer receipt disagrees")
        groups.setdefault(t["episode"], []).append(t)
    initial_state_by_episode = {}
    for episode_index, group in sorted(groups.items()):
        if not 0 <= episode_index < metadata["episodes"]:
            raise ValueError("Invalid episode index in original trial journal")
        task = task_index[metadata["schedule"][episode_index]]
        if any(x["task_id"] != task.id for x in group):
            raise ValueError("Campaign task schedule mismatch")
        model, samples = _load_task(task)
        state = initial_state(
            model, part=task.part, clock_ns=task.initial_clock_ns,
            resource_caps=task.resource_caps,
            max_absolute_error=task.max_absolute_error,
            limits=TargetLimits(max_parallel_units=task.max_parallel_units),
        )
        initial_state_by_episode[episode_index] = state.state_sha256
        best = None
        visited = set()
        if len(group) > metadata["original_vitis_calls_per_episode"]:
            raise ValueError("Episode exceeds original per-task native call budget")
        for j, trial in enumerate(group):
            before_sha = state.state_sha256
            if (trial["step"] != j
                    or trial["episode"] != episode_index
                    or trial.get("method") != metadata["method"]
                    or type(trial.get("rejected_source_proposals_before_native", 0))
                       is not int
                    or not 0 <= trial.get(
                        "rejected_source_proposals_before_native", 0) < 64):
                raise ValueError("Out-of-order, duplicated, or wrong-method native trial")
            # Recreate the exact source-defined action index from the
            # *pre-step* architecture state, not merely a plausible edit.
            original_offers = (
                None, *candidate_actions(state, max_actions=MAX_ACTIONS - 1)
            )
            index = trial["source_action_index"]
            if type(index) is not int or not 0 <= index < len(original_offers):
                raise ValueError("Original GNN action index is not in the source catalog")
            offered = original_offers[index]
            serialized_offer = (
                json.loads(json.dumps(asdict(offered), allow_nan=False))
                if offered is not None else None
            )
            if trial["source_action"] != serialized_offer:
                raise ValueError("Archived action index/edit disagrees with exact compiler menu")
            if metadata.get("clock_regime", "search") in ("fixed", "task_fixed") and (
                index == 0
                or trial["requested_clock_ns"] != task.initial_clock_ns
            ):
                raise ValueError("Fixed-clock campaign contains a clock edit")
            edit = trial["source_action"]
            if edit is not None:
                decision = transition(state, HardwareEdit(**edit))
                if decision.status != "SOURCE_ACCEPTED":
                    raise ValueError("Archived source action is not compiler-legal")
                state = decision.next
            clock = trial["requested_clock_ns"]
            if clock != state.clock_ns:
                decision = transition(
                    state, HardwareEdit("clock", "clock_ns", clock)
                )
                if decision.status != "SOURCE_ACCEPTED":
                    raise ValueError("Archived native clock is not compiler-legal")
                state = decision.next
            if trial["native_state_sha256"] != state.state_sha256:
                raise ValueError("Archived source state digest mismatch")
            if state.state_sha256 == before_sha or state.state_sha256 in visited:
                raise ValueError("Archived trial repeats a complete state or is a no-op")
            visited.add(state.state_sha256)
            case = (directory / "episodes" / f"episode_{episode_index:06d}"
                    / "episode_000000" / f"case_{j:04d}")
            receipt = json.loads(_regular_file(
                case.parent / f"step_{j:04d}.json"
            ).read_text())
            independent = audit_native_case(case, state, samples)
            _validated_native_result(independent, case=case, state=state,
                                     plan=planned_case(state, samples))
            if (receipt["original_case_audit"] != independent
                    or receipt["reward"] != trial["reward"]
                    or receipt.get("reward_mode") != contract["reward_mode"]
                    or receipt.get("reward_reference_ns") != contract["reward_reference_ns"]
                    or receipt["action_index"] != trial["source_action_index"]
                    or receipt["requested_clock_ns"] != trial["requested_clock_ns"]
                    or receipt["state_sha256"] != trial["native_state_sha256"]
                    or receipt["native_case"] != str(case)
                    or independent["state_sha256"] != trial["native_state_sha256"]
                    or original_hls_diagnostics(independent) != trial["original_audit"]
                    or trial["qualified"] is not independent["qualified"]
                    or trial["qualified_latency_ns"] != independent["hls_estimated_latency_ns"]
                    or trial["native_case"] != independent["case"]):
                raise ValueError("Independent original HLS campaign replay disagrees")
            prior_best = best
            if independent["qualified"]:
                latency = independent["hls_estimated_latency_ns"]
                best = latency if best is None else min(best, latency)
            expected_reward = hardware_trial_reward(
                mode=contract["reward_mode"],
                reference_ns=contract["reward_reference_ns"],
                previous_best_ns=prior_best, updated_best_ns=best,
                qualified=independent["qualified"],
                evaluated_latency_ns=independent["hls_estimated_latency_ns"],
                evaluated_clock_ns=state.clock_ns,
            )
            if (abs(float(trial["reward"]) - float(expected_reward)) > 1e-10
                    or trial["best_qualified_latency_ns"] != best):
                raise ValueError("Original HLS objective reward was replaced")
            count += 1
            qualified += int(independent["qualified"])
    for i, record in enumerate(episode_records):
        if (record.get("schema") != "fpgai-research/hardware-rl-episode/v1"
                or record.get("episode") != i
                or record.get("task_id") != metadata["schedule"][i]
                or record.get("initial_state_sha256") != initial_state_by_episode.get(i)
                or record.get("native_calls") != metadata["original_vitis_calls_per_episode"]
                or record.get("native_calls") != len(groups.get(i, ()))
                or record.get("qualified_calls") != sum(
                    bool(x["qualified"]) for x in groups.get(i, ())
                )):
            raise ValueError("Original episode journal or task schedule disagrees")
        group = groups[i]
        last = group[-1] if group else None
        if (last is None
                or record.get("best_qualified_latency_ns") != last["best_qualified_latency_ns"]
                or record.get("no_feasible_design_censored") is not (
                    last["best_qualified_latency_ns"] is None
                )
                or abs(record.get("reward_sum") - sum(
                    float(x["reward"]) for x in group
                )) > 1e-10):
            raise ValueError("Original episode reward/censoring summary was altered")
        if trained:
            updates_per_episode = metadata["ppo_epochs"] if metadata["method"] == "ppo" else 1
            expected_updates = (i+1) * updates_per_episode
            receipt = record.get("gradient_receipt")
            if (not isinstance(receipt, dict)
                    or receipt.get("schema") != "fpgai-research/hardware-rl-episodic-gradient/v1"
                    or receipt.get("algorithm") != metadata["method"]
                    or receipt.get("audited_steps") != calls_per_episode
                    or receipt.get("qualified_steps") != record["qualified_calls"]
                    or receipt.get("target_kind") != ("one_step_td_zero_terminal_bootstrap" if metadata["method"] == "actor_critic" else "discounted_monte_carlo_return")
                    or type(receipt.get("observed_return")) not in (int,float)
                    or not isfinite(receipt["observed_return"])
                    or abs(receipt["observed_return"]-record["reward_sum"])>1e-10
                    or receipt.get("source_state_sha256") != [t["native_state_sha256"] for t in group]
                    or receipt.get("total_optimizer_updates") != expected_updates
                    or len(receipt.get("gradient_epochs", ())) != updates_per_episode):
                raise ValueError("Original episodic optimizer receipt disagrees")
            export = directory / "checkpoints" / f"episode_{i:06d}"
            training = directory / "training_state" / f"episode_{i:06d}"
            hashes = {
                "policy_manifest_sha256": _file_hash(export / "manifest.json"),
                "policy_weights_sha256": _file_hash(export / "shared_hardware_gnn.npz"),
                "training_manifest_sha256": _file_hash(training / "manifest.json"),
                "training_tensors_sha256": _file_hash(training / "training_tensors.npz"),
            }
            pm = json.loads((export / "manifest.json").read_text())
            tm = json.loads((training / "manifest.json").read_text())
            if (hashes != record.get("checkpoint_hashes")
                    or pm.get("weights_sha256") != hashes["policy_weights_sha256"]
                    or tm.get("tensor_file_sha256") != hashes["training_tensors_sha256"]
                    or pm.get("episode") != i or pm.get("task_id") != record["task_id"]
                    or pm.get("campaign_source_sha") != metadata["source_revision_sha"]
                    or pm.get("algorithm") != metadata["method"]
                    or pm.get("seed") != metadata["seed"]
                    or pm.get("message_passing") != metadata["message_passing"]
                    or pm.get("trial_history") != metadata["trial_history"]
                    or pm.get("contract_features") is not metadata["contract_features"]
                    or pm.get("task_manifest_provenance") != metadata["task_definitions"]
                    or pm.get("training_graph_sha256_by_task") != training_graphs
                    or pm.get("online_updates") != expected_updates
                    or pm.get("initial_policy_sha256") != initial_digest
                    or pm.get("runtime_identity") != runtime
                    or tm.get("source_revision_sha") != metadata["source_revision_sha"]
                    or tm.get("algorithm") != metadata["method"]
                    or tm.get("updates") != pm.get("online_updates")):
                raise ValueError("Original episode checkpoint provenance or tensor hashes disagree")
        elif any(record.get(k) is not None for k in (
                "checkpoint_hashes", "evaluation_only_checkpoint", "full_optimizer_rng_snapshot", "gradient_receipt")):
            raise ValueError("Frozen evaluation or classical control contains training checkpoint")
    complete = (
        count == expected and len(episode_records) == metadata["episodes"]
        and len(groups) == metadata["episodes"]
        and (directory / "summary.json").is_file()
    )
    if complete:
        _assert_boundary_inventory(directory, metadata["episodes"],
                                   metadata["original_vitis_calls_per_episode"],
                                   trained=not metadata["evaluation"] and metadata["method"] not in NO_CHECKPOINT_METHODS)
        summary = json.loads(_regular_file(directory / "summary.json").read_text())
        expected_summary = {
            "schema": CAMPAIGN_SCHEMA,
            "status": "COMPLETE_PENDING_INDEPENDENT_CAMPAIGN_AUDIT",
            "native_calls": count, "qualified_calls": qualified,
            "episodes": metadata["episodes"], "method": metadata["method"],
            "split": metadata["split"], "original_case_root": str(directory.absolute()),
            "physical_fpga_measurements": False, "native_replay_completed": False,
        }
        if summary != expected_summary:
            raise ValueError("Original campaign summary disagrees with audited evidence")
    if not complete and not allow_incomplete:
        raise ValueError("Native case count does not match preregistered budget")
    return {
        "schema": "fpgai-research/hardware-rl-campaign-audit/v1",
        "status": "AUDITED_COMPLETE" if complete else "AUDITED_PARTIAL_PROVISIONAL",
        "method": metadata["method"], "split": metadata["split"],
        "original_native_cases_replayed": count,
        "original_native_cases_expected": expected,
        "qualified_cases": qualified,
        "reward_mode": contract["reward_mode"],
        "reward_reference_ns": contract["reward_reference_ns"],
        "source_revision_sha": metadata["source_revision_sha"],
        "network_regime": metadata.get("network_regime", "auto"),
        "clock_regime": metadata.get("clock_regime", "search"),
        "native_vitis_calls_by_audit": 0,
        "physical_routed_timing": False,
        "no_learning_superiority_inferred": True,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True,
                        help="Original JSON manifest of disjoint train/validation/test tasks")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--method", choices=METHODS, default="actor_critic")
    parser.add_argument(
        "--network-regime", choices=NETWORK_REGIMES, default="auto",
        help="auto=legacy; same=one exact ONNX; family=2+ graphs of one operator family; general=2+ graphs; cross_family=2+ operator families",
    )
    parser.add_argument(
        "--clock-regime", choices=CLOCK_REGIMES, default="search",
        help="search=learned 2..32ns clock; fixed=one global clock; task_fixed=distinct per-task fixed clocks, no clock actor",
    )
    parser.add_argument("--reward-mode", choices=HARDWARE_REWARD_MODES,
                        default="best_improvement",
                        help="Original best-improvement baseline or explicit dense audited latency ablation")
    parser.add_argument("--reward-reference-ns", type=float,
                        default=DEFAULT_HARDWARE_REFERENCE_NS,
                        help="Fixed preregistered latency normalization for dense reward only")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--calls-per-episode", type=int, default=10)
    parser.add_argument("--max-total-vitis-calls", type=int)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--ppo-clip", type=float, default=.2)
    parser.add_argument("--no-message-passing", action="store_true")
    parser.add_argument("--no-trial-history", action="store_true")
    parser.add_argument("--no-contract-features", action="store_true")
    parser.add_argument("--evaluation", action="store_true",
                        help="Frozen evaluation; trainable methods require --checkpoint")
    parser.add_argument("--stochastic-evaluation", action="store_true")
    parser.add_argument("--checkpoint",
                        help="Private evaluation-only NPZ checkpoint; no optimizer resumption")
    parser.add_argument("--output-root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute-native", action="store_true")
    mode.add_argument("--audit", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Explicit resume of an audited completed episode boundary")
    parser.add_argument("--stop-after-episodes", type=int,
                        help="Run at most this many complete episodes in this foreground segment")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Only for read-only provisional audit of interrupted studies")
    parser.add_argument("--vitis", default="vitis_hls")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args(argv)
    try:
        if args.allow_incomplete and not args.audit:
            raise ValueError("Incomplete provisional audit flag requires --audit")
        if (args.resume or args.stop_after_episodes is not None) and not args.execute_native:
            raise ValueError("Resume/segment options require explicit --execute-native")
        tasks = read_tasks(args.tasks)
        if args.audit:
            if not args.output_root:
                raise ValueError("--audit requires the original campaign --output-root")
            output = audit_campaign(
                root=args.output_root, tasks=tasks,
                allow_incomplete=args.allow_incomplete,
            )
        else:
            plan = campaign_plan(
                tasks=tasks, split=args.split, method=args.method,
                episodes=args.episodes, calls_per_episode=args.calls_per_episode,
                total_authorized_calls=(None if args.execute_native else args.max_total_vitis_calls),
                seed=args.seed, evaluation=args.evaluation,
                checkpoint=args.checkpoint, hidden=args.hidden,
                ppo_epochs=args.ppo_epochs, ppo_clip=args.ppo_clip,
                message_passing=not args.no_message_passing,
                use_trial_history=not args.no_trial_history, use_contract_features=not args.no_contract_features,
                network_regime=args.network_regime,
                clock_regime=args.clock_regime,
                reward_mode=args.reward_mode,
                reward_reference_ns=args.reward_reference_ns,
            )
            if args.execute_native:
                if not args.output_root or args.max_total_vitis_calls is None:
                    raise ValueError(
                        "--execute-native requires fresh --output-root and "
                        "exact --max-total-vitis-calls"
                    )
                output = run_campaign(
                    tasks=tasks, plan=plan,
                    output_root=args.output_root,
                    authorized_calls=args.max_total_vitis_calls,
                    checkpoint=args.checkpoint,
                    vitis=args.vitis, timeout=args.timeout,
                    stochastic_evaluation=args.stochastic_evaluation,
                    resume=args.resume, stop_after_episodes=args.stop_after_episodes,
                )
            else:
                output = plan
        print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        print(f"Hardware RL campaign stopped: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
