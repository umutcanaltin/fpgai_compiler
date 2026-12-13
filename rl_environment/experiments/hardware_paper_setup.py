"""Prepare the complete FPGAI-RL paper protocol; strictly zero vendor calls.

Create immutable plans and source-only receipts for fixed and learned clocks
on one matched topology-diverse cohort. The separate smoke cohort is selected
without hardware measurements. Never begin native work from this command.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from .hardware_campaign import read_tasks, source_preflight, _source_revision, _runtime_identity, _write_json_new
from .hardware_experiment import (build_plan, _compatible_smoke_plan, _rebuild, experiment_status,
                                  verify_smoke_acceptance, _case_bytes)
from .hardware_campaign import _regular_file, _read_jsonl
from ..evaluation.hardware_capacity import smoke_projection
from ..evaluation.hardware_preflight_receipt import validate_preflight
from ..evaluation.hardware_clock_comparison import clock_comparison_contract
from ..evaluation.hardware_setup_coverage import validate_comprehensive, coverage
from .hardware_regimes import onnx_structure_sha256

DEFAULT_SEEDS = (111, 222, 333, 444, 555)
SCHEMA = "fpgai-research/rl-paper-setup/v1"


def _hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def setup(root, *, seeds=DEFAULT_SEEDS, clock_regimes=("fixed", "search"),
          catalog_seed=111, vitis="vitis_hls", timeout=7200,
          mlp_directory=None, cnn_directory=None, samples_per_task=8,
          transfer_target=None, external_hls4ml=False, comprehensive=False, frequency=False,
          long_training=False):
    from examples.make_hw_rl_benchmark_catalog import make_catalog
    from examples.make_hw_rl_scenario_demo import make_demo_catalog
    from examples.append_hw_rl_trained_mnist import append_mnist
    if type(external_hls4ml) is not bool or (external_hls4ml and "fixed" not in clock_regimes):
        raise ValueError("External hls4ml comparison requires fixed clock regime")
    if not clock_regimes or len(set(clock_regimes)) != len(clock_regimes) or not set(clock_regimes) <= {"fixed","search"}:
        raise ValueError("Choose distinct fixed/search clock regimes")
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("At least three independent registered seeds required")
    if bool(mlp_directory) != bool(cnn_directory):
        raise ValueError("Provide both original private MNIST directories or neither")
    if type(long_training) is not bool:raise ValueError("Explicit Boolean long training flag required")
    if type(frequency) is not bool:raise ValueError("Explicit Boolean frequency study flag required")
    frequency=frequency or comprehensive
    if frequency and "search" not in clock_regimes:raise ValueError("Frequency study requires search clock regime")
    validate_comprehensive(enabled=comprehensive, regimes=clock_regimes, seeds=seeds,
                           trained=bool(mlp_directory and cnn_directory),
                           transfer_target=transfer_target, external=external_hls4ml)
    root = Path(root).expanduser().absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError("Paper setup root is create-only")
    # Verify the original repository/runtime before allocating private data.
    revision = _source_revision()
    runtime = _runtime_identity()
    if shutil.which("g++") is None:
        raise RuntimeError("g++ required for original host-float source preflight")
    root.mkdir(parents=True, exist_ok=False)
    base_path = make_catalog(root / "catalog", seed=catalog_seed, topology_diverse=True,
                             clock_ns=32., samples_per_task=samples_per_task)
    full_path = (append_mnist(base_path, mlp_directory, cnn_directory, root/"application_catalog",
                              samples_per_task=samples_per_task)
                 if mlp_directory else base_path)
    full_tasks = read_tasks(full_path)
    # Choose only a structurally disjoint smoke catalog, before any results.
    # Default demo is preferred; if it overlaps, abort and retain the evidence
    # rather than changing the preregistered full cohort after observation.
    smoke_path = make_demo_catalog(root / "smoke_catalog", seed=catalog_seed, clock_ns=32.)
    smoke_tasks = read_tasks(smoke_path)
    full_heldout = {onnx_structure_sha256(t.onnx) for t in full_tasks if t.split != "train"}
    smoke_exposed = {onnx_structure_sha256(t.onnx) for t in smoke_tasks if t.split != "test"}
    if full_heldout & smoke_exposed:
        raise ValueError("Smoke-exposed graph overlaps heldout full cohort; choose a different catalog seed before native work")
    common = dict(source_sha=revision, reward_mode="dense_latency", reward_reference_ns=10000.,
                  ablations=True, extended_controls=True, bottleneck_control=True,
                  contract_ablation=True, vitis=vitis, timeout=timeout)
    registrations = []
    for regime in clock_regimes:
        study = root / regime
        study.mkdir()
        smoke_file = study / "smoke_plan.json"
        full_file = study / "full_plan.json"
        smoke = build_plan(smoke_tasks, tasks_path=smoke_path, root=study/"smoke_native",
                           profile="smoke", seeds=[seeds[0]], clock_regime=regime, **common)
        smoke_check = source_preflight(smoke_tasks, clock_regime=regime,
                            reward_mode=common["reward_mode"], reward_reference_ns=common["reward_reference_ns"],
                            calls_per_episode=smoke["jobs"][0]["plan"]["original_vitis_calls_per_episode"],
                            policy_plans=[j["plan"] for j in smoke["jobs"]])
        _write_json_new(smoke_file, smoke)
        _write_json_new(study/"smoke_source_preflight.json", smoke_check)
        full = build_plan(full_tasks, tasks_path=full_path, root=study/"full_native",
                          profile="full", seeds=list(seeds), clock_regime=regime,
                          smoke_plan_file=smoke_file, learning_curve=True, long_training=long_training, **common)
        _compatible_smoke_plan(full, full_tasks)
        full_check = source_preflight(full_tasks, clock_regime=regime,
                            reward_mode=common["reward_mode"], reward_reference_ns=common["reward_reference_ns"],
                            calls_per_episode=full["jobs"][0]["plan"]["original_vitis_calls_per_episode"],
                            policy_plans=[j["plan"] for j in full["jobs"]])
        _write_json_new(full_file, full)
        _write_json_new(study/"full_source_preflight.json", full_check)
        for plan, check in ((smoke, smoke_check),(full, full_check)):
            validate_preflight(check,plan)
            if check["native_vitis_calls"] != 0 or Path(plan["root"]).exists():
                raise RuntimeError("Unexpected native allocation during preparation")
        supplemental = {}
        if frequency and regime=="search":
            from .hardware_frequency import prepare as prepare_frequency, BUDGET_KEYS
            f=prepare_frequency(full_file,study/"frequency")
            supplemental["frequency"]={"manifest_sha256":_hash(study/"frequency"/"frequency.json"),
                **{k:f[k] for k in BUDGET_KEYS}}
        if transfer_target is not None:
            from .hardware_device_transfer import prepare as prepare_transfer
            transfer = prepare_transfer(full_file, study/"device_transfer", transfer_target)
            supplemental["device_transfer"] = {"manifest_sha256":_hash(study/"device_transfer"/"transfer.json"),
                "target_smoke_calls":transfer["target_smoke_calls"],"target_evaluation_calls":transfer["target_evaluation_calls"]}
        if external_hls4ml and regime=="fixed":
            from .hardware_external import prepare as prepare_external
            external = prepare_external(full_file, study/"external_hls4ml", grid=True)
            supplemental["external_hls4ml"] = {"manifest_sha256":_hash(study/"external_hls4ml"/"external.json"),
                "max_native_calls":external["max_native_calls"],"prepared_native_calls":external["prepared_native_calls"]}
        registrations.append({
            "clock_regime": regime, "smoke_plan": str(smoke_file), "full_plan": str(full_file),
            "smoke_plan_sha256": _hash(smoke_file), "full_plan_sha256": _hash(full_file),
            "smoke_preflight_sha256": _hash(study/"smoke_source_preflight.json"),
            "full_preflight_sha256": _hash(study/"full_source_preflight.json"),
            "smoke_calls": smoke["total_native_call_budget"], "full_calls": full["total_native_call_budget"],
            "full_native_calls_by_split": full["native_calls_by_split"],
            "full_job_count": len(full["jobs"]), "full_graphs_by_split": full["distinct_graphs_by_split"],
            "separate_reference_native_calls":len(full["registered_followup"]["reference_task_ids"]),
            "separate_max_vivado_calls":full["registered_followup"]["physical_max_vivado_calls"],
            "separate_hybrid_vivado_calls":full["registered_hybrid_physical"]["max_vivado_calls"],
            "separate_hybrid_smoke_vivado_calls":smoke["registered_hybrid_physical"]["max_vivado_calls"],
            "separate_warm_start_hls_calls":full["registered_warm_start"]["max_native_calls"],
            "separate_warm_start_smoke_hls_calls":smoke["registered_warm_start"]["max_native_calls"],
            "separate_family_transfer_hls_calls":full["registered_family_transfer"]["max_native_calls"],
            "separate_family_transfer_smoke_hls_calls":smoke["registered_family_transfer"]["max_native_calls"],
            "supplemental_studies":supplemental,
            "native_launches_authorized": False,
        })
    if _source_revision() != revision or _runtime_identity() != runtime:
        raise RuntimeError("Source/runtime changed during paper setup")
    result = {"schema":SCHEMA, "status":"SOURCE_SETUP_COMPLETE_NATIVE_NOT_QUALIFIED",
              "source_revision_sha":revision, "runtime_identity":runtime,
              "seeds":list(seeds), "catalog_seed":catalog_seed, "registrations":registrations,
              "full_catalog":str(full_path), "smoke_catalog":str(smoke_path),
              "full_catalog_sha256":_hash(full_path), "smoke_catalog_sha256":_hash(smoke_path),
              "trained_application_models_included":bool(mlp_directory),
              "total_planned_native_calls":sum(s["smoke_calls"]+s["full_calls"] for s in registrations),
              "total_separate_reference_vitis_calls":sum(s["separate_reference_native_calls"] for s in registrations),
              "total_separate_max_vivado_calls":sum(s["separate_max_vivado_calls"]+s["separate_hybrid_vivado_calls"]+s["separate_hybrid_smoke_vivado_calls"] for s in registrations),
              "total_separate_warm_hls_calls":sum(s["separate_warm_start_hls_calls"]+s["separate_warm_start_smoke_hls_calls"] for s in registrations),
              "total_separate_family_transfer_hls_calls":sum(s["separate_family_transfer_hls_calls"]+s["separate_family_transfer_smoke_hls_calls"] for s in registrations),
              "main_native_budget_excludes_reference_and_vivado":True,
              "total_separate_transfer_hls_calls":sum(s["supplemental_studies"].get("device_transfer",{}).get("target_smoke_calls",0)+s["supplemental_studies"].get("device_transfer",{}).get("target_evaluation_calls",0) for s in registrations),
              "total_separate_external_max_hls_calls":sum(s["supplemental_studies"].get("external_hls4ml",{}).get("max_native_calls",0) for s in registrations),
              "native_calls_by_setup":0, "native_training_started":False,
              "fixed_search_separate_studies":True,
              "registered_clock_comparison":clock_comparison_contract(clock_regimes),
              "physical_implementation_qualified":False,
              "comprehensive_requested":comprehensive,
              "protocol_coverage":coverage(registrations,trained=bool(mlp_directory),comprehensive=comprehensive)}
    _write_json_new(root/"setup.json", result)
    return result


def readiness(root,*,include_native_inventory=True):
    """Revalidate registration; optionally replay smoke and inspect native inventory.

    Source-only mode validates the same pinned catalogs, plans, compiler/runtime,
    preflight receipts, supplemental registrations and budget identities. It
    does not establish native readiness or authorize a launch. Original native
    launch/report runners continue to independently audit all prerequisites.
    """
    if type(include_native_inventory) is not bool:raise ValueError("Invalid readiness inventory option")
    root = Path(root).expanduser().absolute()
    saved = json.loads(_regular_file(root/"setup.json").read_text())
    if saved.get("schema") != SCHEMA or saved.get("status") != "SOURCE_SETUP_COMPLETE_NATIVE_NOT_QUALIFIED":
        raise ValueError("Missing complete original paper setup")
    if saved["source_revision_sha"] != _source_revision() or saved["runtime_identity"] != _runtime_identity():
        raise ValueError("Original setup source/runtime differs")
    for kind in ("full","smoke"):
        if _hash(saved[f"{kind}_catalog"]) != saved[f"{kind}_catalog_sha256"]:
            raise ValueError("Original paper catalog changed")
    if saved.get("registered_clock_comparison") != clock_comparison_contract([r["clock_regime"] for r in saved["registrations"]]):
        raise ValueError("Original clock comparison contract changed")
    expected_coverage=coverage(saved["registrations"],trained=saved["trained_application_models_included"],
                               comprehensive=saved["comprehensive_requested"])
    if saved.get("protocol_coverage")!=expected_coverage:
        raise ValueError("Original protocol coverage and budgets changed")
    rows = []
    for reg in saved["registrations"]:
        regime=reg["clock_regime"]
        study=root/regime
        plans={}
        for kind in ("smoke","full"):
            path=study/f"{kind}_plan.json"
            receipt_path=study/f"{kind}_source_preflight.json"
            if str(path)!=reg[f"{kind}_plan"] or _hash(path)!=reg[f"{kind}_plan_sha256"] or _hash(receipt_path)!=reg[f"{kind}_preflight_sha256"]:
                raise ValueError("Original setup plan or source-preflight receipt changed")
            plans[kind]=json.loads(_regular_file(path).read_text())
            tasks=_rebuild(plans[kind])
            preflight=json.loads(_regular_file(receipt_path).read_text())
            validate_preflight(preflight,plans[kind])
        _compatible_smoke_plan(plans["full"],_rebuild(plans["full"]))
        supplements=reg["supplemental_studies"]
        supplemental_status={}
        if "frequency" in supplements:
            from .hardware_frequency import load as load_frequency, BUDGET_KEYS
            folder=study/"frequency"
            if _hash(folder/"frequency.json")!=supplements["frequency"]["manifest_sha256"]:
                raise ValueError("Original frequency registration changed")
            f,_,fplans=load_frequency(folder)
            if any(f[k]!=supplements["frequency"][k] for k in BUDGET_KEYS):
                raise ValueError("Original frequency budgets changed")
            if include_native_inventory:
                supplemental_status["frequency"]={"smoke_status":experiment_status(fplans["smoke"]),
                    "full_status":experiment_status(fplans["full"]),"frequency_contract":f["frequency_contract"]}
        if "device_transfer" in supplements:
            from .hardware_device_transfer import load as load_transfer
            folder=study/"device_transfer"
            if _hash(folder/"transfer.json")!=supplements["device_transfer"]["manifest_sha256"]:
                raise ValueError("Original transfer registration changed")
            transfer,_,_,target_smoke=load_transfer(folder)
            if any(supplements["device_transfer"][k]!=transfer[k] for k in ("target_smoke_calls","target_evaluation_calls")):
                raise ValueError("Original transfer budgets differ from pinned registration")
            if include_native_inventory:
                supplemental_status["device_transfer"]={"target_smoke_status":experiment_status(target_smoke),
                    "registered_evaluation_jobs":len(transfer["jobs"]),
                    "fresh_evaluation_calls":sum(j["plan"]["planned_max_original_vitis_calls"] for j in transfer["jobs"] if not Path(j["root"]).exists())}
        if "external_hls4ml" in supplements:
            from .hardware_external import _load as load_external
            folder=study/"external_hls4ml"
            if _hash(folder/"external.json")!=supplements["external_hls4ml"]["manifest_sha256"]:
                raise ValueError("Original external registration changed")
            _,external,_,_=load_external(folder)
            if any(supplements["external_hls4ml"][k]!=external[k] for k in ("max_native_calls","prepared_native_calls")):
                raise ValueError("Original external budgets differ from pinned registration")
            if include_native_inventory:
                supplemental_status["external_hls4ml"]={"registered_cases":len(external["cases"]),
                    "source_ready_cases":sum(x["prepared"] for x in external["cases"]),
                    "source_unavailable_cases":sum(not x["prepared"] for x in external["cases"]),
                    "fresh_prepared_cases":sum(x["prepared"] and not (folder/x["case_id"]/".launch").exists() for x in external["cases"])}
        if (reg["smoke_calls"]!=plans["smoke"]["total_native_call_budget"]
            or reg["full_calls"]!=plans["full"]["total_native_call_budget"]
            or reg["full_native_calls_by_split"]!=plans["full"]["native_calls_by_split"]
            or reg["separate_reference_native_calls"]!=len(plans["full"]["registered_followup"]["reference_task_ids"])
            or reg["separate_max_vivado_calls"]!=plans["full"]["registered_followup"]["physical_max_vivado_calls"]
            or reg["separate_hybrid_vivado_calls"]!=plans["full"]["registered_hybrid_physical"]["max_vivado_calls"]
            or reg["separate_hybrid_smoke_vivado_calls"]!=plans["smoke"]["registered_hybrid_physical"]["max_vivado_calls"]
            or reg["separate_warm_start_hls_calls"]!=plans["full"]["registered_warm_start"]["max_native_calls"]
            or reg["separate_warm_start_smoke_hls_calls"]!=plans["smoke"]["registered_warm_start"]["max_native_calls"]
            or reg["separate_family_transfer_hls_calls"]!=plans["full"]["registered_family_transfer"]["max_native_calls"]
            or reg["separate_family_transfer_smoke_hls_calls"]!=plans["smoke"]["registered_family_transfer"]["max_native_calls"]):
            raise ValueError("Original setup main/follow-up budgets differ from pinned plans")
        if not include_native_inventory:
            rows.append({"clock_regime":regime,"source_registration_revalidated":True,
                         "native_inventory_checked":False,"smoke_accepted":None})
            continue
        smoke_status=experiment_status(plans["smoke"])
        full_status=experiment_status(plans["full"])
        row={"clock_regime":regime,"smoke_status":smoke_status,"full_status":full_status,
             "smoke_accepted":False,"capacity_projection":None,
             "supplemental_status":supplemental_status,
             "warm_start_registration":plans["full"]["registered_warm_start"],
             "warm_start_smoke_registration":plans["smoke"]["registered_warm_start"],
             "hybrid_physical_registration":plans["full"]["registered_hybrid_physical"],
             "hybrid_physical_smoke_registration":plans["smoke"]["registered_hybrid_physical"]}
        if plans["full"]["registered_warm_start"]["enabled"]:
            from .hardware_warm_start import phase_inventory
            row["warm_start_status"]=phase_inventory(plans["full"],study/"warm_full_native")
            row["warm_start_smoke_status"]=phase_inventory(plans["smoke"],study/"warm_smoke_native")
            row["warm_root_convention"]={"full":str(study/"warm_full_native"),"smoke":str(study/"warm_smoke_native")}
        if plans["full"]["registered_family_transfer"]["enabled"]:
            from .hardware_family_transfer import status as family_status
            row["family_transfer_status"]=family_status(plans["full"],study/"family_full_native")
            row["family_transfer_smoke_status"]=family_status(plans["smoke"],study/"family_smoke_native")
            row["family_root_convention"]={"full":str(study/"family_full_native"),"smoke":str(study/"family_smoke_native")}
        try:
            acceptance=verify_smoke_acceptance(plans["smoke"])
            row["smoke_accepted"]=True
            sizes,durations=[],[]
            for job in plans["smoke"]["jobs"]:
                for trial in _read_jsonl(Path(job["root"])/"trials.jsonl"):
                    case=Path(trial["native_case"])
                    sizes.append(_case_bytes(case))
                    record=json.loads(_regular_file(case/"vitis_invocation.json").read_text())
                    durations.append(record.get("duration_seconds"))
            row["capacity_projection"]=smoke_projection(sizes,durations,full_status["fresh_job_native_calls"],
                                                        free_bytes=shutil.disk_usage(study).free)
            row["smoke_acceptance"]=acceptance
        except (ValueError,OSError,KeyError,TypeError,RuntimeError) as error:
            row["remaining_gate_or_projection_blocker"]=str(error)
        rows.append(row)
    return {"status":"SOURCE_SETUP_REVALIDATED","native_calls_by_readiness":0,
            "native_launches_authorized":False,"studies":rows,
            "native_inventory_checked":include_native_inventory,
            "both_regimes_share_test_models_not_independent":True,
            "protocol_coverage":expected_coverage}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--status",action="store_true",help="Revalidate completed original setup and smoke-derived capacity; no native calls")
    p.add_argument("--seed", action="append", type=int)
    p.add_argument("--clock-regime", action="append", choices=("fixed","search"))
    p.add_argument("--catalog-seed",type=int,default=111)
    p.add_argument("--vitis",default="vitis_hls")
    p.add_argument("--timeout",type=int,default=7200)
    p.add_argument("--mlp-directory")
    p.add_argument("--cnn-directory")
    p.add_argument("--samples-per-task",type=int,default=8)
    p.add_argument("--transfer-target-json")
    p.add_argument("--external-hls4ml",action="store_true")
    p.add_argument("--comprehensive",action="store_true",help="Require both clock regimes, five seeds, original trained models, explicit transfer target, external grid and frequency study")
    p.add_argument("--long-training",action="store_true",help="Register 1000 training episodes per learned treatment and seed in every full main study")
    p.add_argument("--frequency",action="store_true",help="Register a separate maximum-clock training and heldout study; implied by comprehensive")
    a=p.parse_args(argv)
    try:
        if a.status:
            if a.seed or a.clock_regime or a.mlp_directory or a.cnn_directory or a.transfer_target_json or a.external_hls4ml or a.comprehensive or a.frequency or a.long_training:
                raise ValueError("Existing setup status uses pinned inputs")
            result=readiness(a.root)
            print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
            return 0
        result=setup(a.root, seeds=a.seed or DEFAULT_SEEDS,
                     clock_regimes=a.clock_regime or ("fixed","search"),
                     catalog_seed=a.catalog_seed,vitis=a.vitis,timeout=a.timeout,
                     mlp_directory=a.mlp_directory,cnn_directory=a.cnn_directory,
                     samples_per_task=a.samples_per_task,
                     transfer_target=json.loads(_regular_file(Path(a.transfer_target_json)).read_text()) if a.transfer_target_json else None,
                     external_hls4ml=a.external_hls4ml,comprehensive=a.comprehensive,frequency=a.frequency,
                     long_training=a.long_training)
        print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
        return 0
    except (ValueError,TypeError,KeyError,OSError,RuntimeError,ImportError) as exc:
        print(f"Paper setup stopped: {type(exc).__name__}: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
