"""Bounded original hls4ml default and fixed-grid comparator.

Dense rank-two base-test graphs only: avoids pretending that CNN NCHW
layout or unsupported Gemm import has been verified. Every registered
graph retains its source/conversion/native status. The comparison is
one-shot or budget-matched fixed-grid search, not a third-party optimizer reproduction or bit-exact equivalence.
Original native tools require explicit foreground one-case authorization.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from .hardware_campaign import _regular_file, _write_json_new, _source_revision, _load_task
from .hardware_experiment import _rebuild, _check_full_launch
from .hardware_followup import _audited_full
from .hardware_report import _csv
from ..environments.hardware_space import RESOURCE_NAMES
from ..timing import parse_hls_timing
from ..evaluation.hardware_external_grid import grid_contract, case_id, budget_rows, QUALIFIED, INFEASIBLE
from ..evaluation.hardware_external_outcomes import (FAILED_ATTEMPT,validate_external_attempt,
    validate_external_result,summarize_external_attempts)
from fpgai_research.experiments.hls4ml_baseline import prepare_baseline
from fpgai_research.experiments.hls4ml_csim_stage import csim_only_options,safe_project
from fpgai_research.experiments.hls4ml_csim_numeric import numeric_matrix
from fpgai_research.experiments.hls4ml_csim_native_observation import discover_selected_csim_results
from fpgai_research.experiments.hls4ml_frontend_readiness import PINNED_HLS4ML_VERSION
from fpgai_research.experiments.results import _native_tool_identity
from fpgai_research.model_ir.contracts import ArchitectureRequest
from fpgai_research.toolchains.vitis_hls.package import parse_csynth_xml

SCHEMA="fpgai-research/rl-external-hls4ml/v1"


def _sha(path):
    return sha256(_regular_file(Path(path)).read_bytes()).hexdigest()


def _json(path):
    return json.loads(_regular_file(Path(path)).read_text())


def _inventory(project):
    safe_project(project)
    return {str(p.relative_to(project)):_sha(p) for p in sorted(project.rglob("*")) if p.is_file()}


def _firmware_digest(inventory):
    # Generated firmware and weights only; exclude path-bearing project config.
    files={k:v for k,v in inventory.items() if k.startswith("firmware/")}
    if not files:raise ValueError("Original hls4ml firmware inventory missing")
    return sha256(json.dumps(files,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _verify_inventory(project,expected,*,fresh=False):
    for name,digest in expected.items():
        p=project/name
        if not p.resolve().is_relative_to(project.resolve()) or _sha(p)!=digest:
            raise ValueError("External original source or test data changed")
    if fresh and _inventory(project)!=expected:
        raise ValueError("External project already changed or contains unregistered files")


def _registered(source,tasks,*,grid=False):
    if source["options"]["profile"]!="full" or source["options"]["clock_regime"]!="fixed":
        raise ValueError("External default reference requires fixed-clock full study")
    base=set(source["registered_analysis"]["primary_test_task_ids"])
    ids=[t.id for t in tasks if t.id in base and source["operator_family_by_task"][t.id]=="dense_matmul"]
    if not ids:raise ValueError("No registered dense base-test graphs")
    default=ArchitectureRequest()
    budgets={j["plan"]["original_vitis_calls_per_episode"] for j in source["jobs"] if j["plan"]["split"]=="test"}
    if len(budgets)!=1:raise ValueError("Original test budgets differ")
    variants=grid_contract(next(iter(budgets)),grid=grid)
    if variants[0]["precision_bits"]!=default.precision_bits or variants[0]["integer_bits"]!=default.integer_bits:
        raise ValueError("Original default architecture differs from first external grid point")
    return {"task_ids":ids,"grid":grid,"variants":variants,"hls4ml_version":PINNED_HLS4ML_VERSION,
            "precision_bits":default.precision_bits,"integer_bits":default.integer_bits,
            "reuse_factor":1,"backend":"Vitis","io_type":"io_parallel",
            "expected_hls_calls_per_supported_task":len(variants),"source_conversion_failures_retained":True,
            "compare_only_first_source_search_trial":not grid,
            "full_search_budget_equivalence_claimed":False,
            "matched_full_budget_requires_all_original_slots":True,
            "duplicate_effective_generated_designs_are_not_native_calls":True,
            "grid_optimizer_is_our_fixed_schedule_not_third_party_algorithm":True,
            "bit_exact_arithmetic_claimed":False,
            "source_policy_training_cost_excluded_from_one_shot_comparison":True,
            "scope":"rank_two_dense_base_tasks_only"}


def _reference(task):
    import onnxruntime as ort
    model,samples=_load_task(task)
    if len(model.inputs)!=1 or len(model.outputs)!=1:
        raise ValueError("External comparator requires one input and output")
    input_shape=tuple(model.tensor(model.inputs[0]).shape)
    output_shape=tuple(model.tensor(model.outputs[0]).shape)
    if len(input_shape)!=2 or len(output_shape)!=2 or input_shape[0]!=1 or output_shape[0]!=1:
        raise ValueError("No external layout claim for non-rank-two batch-one graphs")
    session=ort.InferenceSession(str(task.onnx),providers=["CPUExecutionProvider"])
    x=np.ascontiguousarray(samples.reshape(len(samples),input_shape[1]))
    rows=[]
    for sample in samples:
        y=session.run(None,{session.get_inputs()[0].name:sample})
        if len(y)!=1 or y[0].shape!=output_shape or y[0].dtype!=np.float32:
            raise ValueError("External ONNX reference shape/type differs")
        rows.append(y[0][0])
    y=np.ascontiguousarray(np.stack(rows))
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("Nonfinite original reference")
    return x,y


def _text(array):
    lines=[" ".join(format(float(v),".9g") for v in row) for row in array]
    raw="\n".join(lines)+"\n"
    if not np.array_equal(numeric_matrix(raw,rows=array.shape[0],columns=array.shape[1]).astype(np.float32),array):
        raise ValueError("External testbench float32 serialization changed")
    return raw


def _options(raw):
    # Reuse the repository's exact build-option parser, then authorize only
    # CSim and HLS synthesis in the generated Vitis project.
    canonical=csim_only_options(raw)
    result,n=re.subn(r"(?m)^(\s*synth\s+)0\s*$",r"\g<1>1",canonical)
    if n!=1:raise ValueError("No unique synthesis option")
    return result


def prepare(source_plan,root,*,grid=False):
    import hls4ml
    if str(hls4ml.__version__)!=PINNED_HLS4ML_VERSION:
        raise ValueError("Install the pinned original hls4ml release")
    source_plan=Path(source_plan).expanduser().absolute()
    source=_json(source_plan)
    tasks=_rebuild(source)
    registration=_registered(source,tasks,grid=grid)
    if any(Path(j["root"]).exists() for j in source["jobs"]):
        raise ValueError("Register external comparison before native source study")
    smoke=_json(source["options"]["smoke_plan_file"])
    if any(Path(j["root"]).exists() for j in smoke["jobs"]):
        raise ValueError("Register external comparison before source smoke")
    root=Path(root).expanduser().absolute()
    if root.exists() or root.is_symlink() or root.is_relative_to(Path(source["root"])):
        raise ValueError("External comparison root must be fresh and separate")
    root.mkdir(parents=True,exist_ok=False)
    cases=[]
    for task in tasks:
        if task.id not in registration["task_ids"]:continue
        seen=set()
        for variant in registration["variants"]:
            ident=case_id(task.id,variant["slot"],grid)
            row={"task_id":task.id,"case_id":ident,**variant,"onnx_sha256":task.onnx_sha256,"samples_sha256":task.samples_sha256,
                 "part":task.part,"clock_ns":task.initial_clock_ns,"caps":list(task.resource_caps),
                 "max_absolute_error":task.max_absolute_error,"prepared":False}
            try:
                x,y=_reference(task)
                case=root/ident
                case.mkdir()
                project=case/"project"
                try:
                    receipt=prepare_baseline(model_path=task.onnx,output_dir=project,
                        bits=variant["precision_bits"],integer=variant["integer_bits"],
                        reuse_factor=variant["reuse_factor"],part=task.part,
                        clock_ns=task.initial_clock_ns,adapt_onnx_names=True)
                except ImportError:
                    raise
                except Exception as error:
                    # Third-party parser/writer exceptions vary by release.
                    # Record the failed requested slot, not fabricated infeasibility.
                    cases.append({**row,"status":"EXTERNAL_CONVERSION_FAILED_NO_REPLACEMENT",
                                  "reason":f"{type(error).__name__}: {error}"[:500]})
                    continue
                if (receipt["model_sha256"]!=task.onnx_sha256
                        or receipt["hls4ml_version"]!=PINNED_HLS4ML_VERSION
                        or receipt["native_synthesis"]!="NOT_EXECUTED"):
                    raise ValueError("Original hls4ml E1 receipt differs")
                safe_project(project)
                options=_regular_file(project/"build_opt.tcl")
                options.write_text(_options(options.read_text()))
                tb=project/"tb_data"
                tb.mkdir(exist_ok=True)
                (tb/"tb_input_features.dat").write_text(_text(x))
                (tb/"tb_output_predictions.dat").write_text(_text(y))
                _regular_file(project/"build_prj.tcl")
                if list(project.rglob("*_csynth.xml")) or list(project.rglob("csim_results.log")):
                    raise ValueError("External preparation unexpectedly contains native results")
                inventory=_inventory(project)
                effective=_firmware_digest(inventory)
                if effective in seen:
                    cases.append({**row,"status":"DUPLICATE_GENERATED_DESIGN_NO_NATIVE_CALL",
                                  "project_files_sha256":inventory,"firmware_sha256":effective})
                    continue
                seen.add(effective)
                cases.append({**row,"firmware_sha256":effective,"prepared":True,"status":"SOURCE_READY_NOT_NATIVE",
                              "inputs":list(x.shape),"outputs":list(y.shape),
                              "project_files_sha256":inventory})
            except (ValueError,OSError,RuntimeError,TypeError,KeyError,NotImplementedError,AssertionError) as error:
                cases.append({**row,"status":"CONVERSION_OR_STAGING_UNAVAILABLE_NO_REPLACEMENT",
                              "reason":f"{type(error).__name__}: {error}"[:500]})
    result={"schema":SCHEMA,"source_revision_sha":source["source_revision_sha"],
            "source_plan":str(source_plan),"source_plan_sha256":_sha(source_plan),
            "root":str(root),"registration":registration,"cases":cases,
            "native_calls_by_prepare":0,"max_native_calls":len(cases),
            "prepared_native_calls":sum(c["prepared"] for c in cases),
            "external_qor_qualified_by_prepare":False}
    _write_json_new(root/"external.json",result)
    return result


def _load(root):
    root=Path(root).expanduser().absolute()
    saved=_json(root/"external.json")
    if saved.get("schema")!=SCHEMA or saved["source_revision_sha"]!=_source_revision() or saved["root"]!=str(root):
        raise ValueError("External source revision or root changed")
    if _sha(saved["source_plan"])!=saved["source_plan_sha256"]:raise ValueError("Source plan changed")
    source=_json(saved["source_plan"])
    tasks=_rebuild(source)
    reg=saved["registration"]
    if _registered(source,tasks,grid=reg["grid"])!=reg:raise ValueError("External registration changed")
    expected=[(task,case_id(task,v["slot"],reg["grid"]),v) for task in reg["task_ids"] for v in reg["variants"]]
    actual=[(row["task_id"],row["case_id"],{k:row[k] for k in ("slot","precision_bits","integer_bits","reuse_factor")}) for row in saved["cases"]]
    if actual!=expected:raise ValueError("External task or variant inventory changed")
    if (saved["max_native_calls"]!=len(saved["cases"])
        or saved["prepared_native_calls"]!=sum(row["prepared"] is True for row in saved["cases"])
        or any(type(row["prepared"]) is not bool for row in saved["cases"])):
        raise ValueError("Original external native slot budget changed")
    seen={}
    index={t.id:t for t in tasks}
    for row in saved["cases"]:
        t=index[row["task_id"]]
        if (row["onnx_sha256"],row["samples_sha256"],row["part"],row["clock_ns"],row["caps"],row["max_absolute_error"])!=(t.onnx_sha256,t.samples_sha256,t.part,t.initial_clock_ns,list(t.resource_caps),t.max_absolute_error):
            raise ValueError("External task constraints changed")
        if row["prepared"] or row["status"]=="DUPLICATE_GENERATED_DESIGN_NO_NATIVE_CALL":
            p=root/row["case_id"]/"project"
            _verify_inventory(p,row["project_files_sha256"])
            effective=_firmware_digest(row["project_files_sha256"])
            if row["firmware_sha256"]!=effective:raise ValueError("External firmware digest changed")
            previous=seen.setdefault(t.id,set())
            if row["prepared"] == (effective in previous):raise ValueError("External duplicate firmware disposition changed")
            if not row["prepared"]:continue
            previous.add(effective)
            e1=_json(p/"research_baseline.json")
            reg=saved["registration"]
            if (e1.get("schema")!="fpgai-research/hls4ml-baseline/v2"
                or e1.get("model_sha256")!=t.onnx_sha256
                or e1.get("hls4ml_version")!=reg["hls4ml_version"]
                or e1.get("part")!=t.part or e1.get("clock_ns")!=t.initial_clock_ns
                or e1.get("reuse_factor")!=row["reuse_factor"]
                or e1.get("precision")!=f"ap_fixed<{row['precision_bits']},{row['integer_bits']},AP_RND,AP_SAT>"
                or e1.get("backend")!="Vitis" or e1.get("io_type")!="io_parallel"
                or e1.get("native_synthesis")!="NOT_EXECUTED"):
                raise ValueError("Original external source receipt no longer matches registered compiler configuration")
            for item in e1["generated_cpp_source_inventory"]:
                rel=item["relative_path"]
                if row["project_files_sha256"].get(rel)!=item["sha256"]:
                    raise ValueError("Original external generated C++ source identity changed")
            options=(p/"build_opt.tcl").read_text()
            if options!=_options(options):
                raise ValueError("External build options differ from registered CSim+CSynth stages")
            x,y=_reference(t)
            if (list(x.shape)!=row["inputs"] or list(y.shape)!=row["outputs"]
                or (p/"tb_data"/"tb_input_features.dat").read_text()!=_text(x)
                or (p/"tb_data"/"tb_output_predictions.dat").read_text()!=_text(y)):
                raise ValueError("External testbench no longer matches original ONNX inputs/reference")
    return root,saved,source,index


def _observations(project,case,row,receipt,*,identity):
    result={"task_id":row["task_id"],"case_id":row["case_id"],"slot":row["slot"],"qualified":False,"qualified_latency_ns":None,
            "raw_metrics":None,"numeric_max_absolute_error":None,"timing":None,
            "status":"NATIVE_INVOCATION_NOT_QUALIFIED"}
    _verify_inventory(project,row["project_files_sha256"])
    if not _native_tool_identity(receipt,"vitis_hls"):
        raise ValueError("Original external vendor identity missing")
    outcome=validate_external_attempt(receipt,prepared_hashes=row["project_files_sha256"],
        stdout_hash=_sha(case/"stdout.log"),stderr_hash=_sha(case/"stderr.log"),identity=identity)
    if outcome==FAILED_ATTEMPT:
        return {**result,"status":outcome,"returncode":receipt["returncode"],"timed_out":receipt["timed_out"],
                "duration_seconds":receipt["duration_seconds"],"design_infeasibility_proven":False}

    try:
        if "CSim done with 0 errors" not in (case/"stdout.log").read_text(errors="replace"):
            raise ValueError("Original successful CSim marker missing")
        numeric=discover_selected_csim_results(case)
        reports=[p for p in project.rglob("fpgairesearch_baseline_csynth.xml")
                 if "syn" in p.parts and "report" in p.parts]
        if len(reports)!=1:raise ValueError("Missing or ambiguous whole-top original HLS report")
        xml=reports[0]
        if receipt["original_outputs_sha256"]!={str(p.relative_to(project)):_sha(p) for p in (numeric,xml)}:
            raise ValueError("External native result or XML hash changed")
        reference=numeric_matrix((project/"tb_data"/"tb_output_predictions.dat").read_text(),*row["outputs"])
        observed=numeric_matrix(numeric.read_text(),*row["outputs"])
        error=float(np.abs(reference-observed).max())
        parsed=parse_csynth_xml(str(xml))
        m=parsed["measurements"]
        timing=parse_hls_timing(xml,row["clock_ns"])
        import xml.etree.ElementTree as ET
        tree=ET.parse(xml).getroot()
        parts=[p.text.strip() for p in tree.findall("./UserAssignments/Part") if p.text]
        if parts!=[row["part"]]:raise ValueError("Original reported target part not verified")
        # No fallback assumption about the hls4ml Tcl uncertainty.
        same_uncertainty=abs(timing["hls_clock_uncertainty_ns"]-round(row["clock_ns"]*.27,2))<=.0001
        counts={k:int(m[k]) if isinstance(m.get(k),str) and m[k].isdecimal() else None for k in RESOURCE_NAMES}
        cycles=int(m["latency_worst"]) if isinstance(m.get("latency_worst"),str) and m["latency_worst"].isdecimal() else None
        complete=bool(same_uncertainty and cycles is not None and cycles>0 and all(counts[k] is not None for k in RESOURCE_NAMES))
        good=bool(complete and error<=row["max_absolute_error"] and timing["hls_timing_feasible"]
                  and all(counts[k]<=cap for k,cap in zip(RESOURCE_NAMES,row["caps"])))
        result.update(status=QUALIFIED if good else INFEASIBLE if complete else "NATIVE_OBSERVATION_INCOMPARABLE",
                      qualified=bool(good),qualified_latency_ns=cycles*row["clock_ns"] if good else None,
                      raw_metrics=m,numeric_max_absolute_error=error,timing=timing,
                      matched_hls_uncertainty=same_uncertainty)
    except (ValueError,OSError,KeyError,TypeError) as e:
        result.update(status="NATIVE_OUTPUT_NOT_AUDITED",reason=str(e))
    return result


def run_case(root,ident,authorize):
    if type(authorize) is not int or authorize!=1:raise ValueError("Exact one original external HLS call required")
    root,saved,source,_=_load(root)
    row=next((r for r in saved["cases"] if r["case_id"]==ident and r["prepared"]),None)
    if row is None:raise ValueError("Unknown or unavailable external case")
    _,acceptance,_=_audited_full(source)
    case=root/ident;project=case/"project"
    _verify_inventory(project,row["project_files_sha256"],fresh=True)
    if any((case/n).exists() or (case/n).is_symlink() for n in ("native.json","stdout.log","stderr.log",".launch")):
        raise FileExistsError("External native attempt already exists; no retry")
    opts=source["options"]
    _check_full_launch(acceptance,vitis=opts["vitis"],root=case,calls=1)
    exe=shutil.which(opts["vitis"])
    with (case/".launch").open("x"):
        env=os.environ.copy();env["LC_ALL"]="C";start=time.monotonic()
        timed_out=False
        with (case/"stdout.log").open("xb") as out,(case/"stderr.log").open("xb") as err:
            proc=subprocess.Popen([exe,"-f","build_prj.tcl"],cwd=project,env=env,stdout=out,stderr=err,start_new_session=True)
            try:
                proc.wait(timeout=opts["timeout"])
            except BaseException as e:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait()
                if not isinstance(e,subprocess.TimeoutExpired):raise
                timed_out=True
        _verify_inventory(project,row["project_files_sha256"])
        outputs={}
        if proc.returncode==0 and not timed_out:
            try:
                numeric=discover_selected_csim_results(case)
                reports=[p for p in project.rglob("fpgairesearch_baseline_csynth.xml") if "syn" in p.parts and "report" in p.parts]
                if len(reports)==1:
                    outputs={str(p.relative_to(project)):_sha(p) for p in (numeric,reports[0])}
            except (OSError,ValueError):pass
        receipt={"tool":"vitis_hls","executable":str(Path(exe).resolve()),
                 "tool_version_output":acceptance["tool_identity"]["version_output"],
                 "returncode":proc.returncode,"timed_out":timed_out,
                 "completed_successfully":proc.returncode==0 and not timed_out,
                 "duration_seconds":time.monotonic()-start,
                 "prepared_files_sha256":row["project_files_sha256"],
                 "stdout_sha256":_sha(case/"stdout.log"),"stderr_sha256":_sha(case/"stderr.log"),
                 "original_outputs_sha256":outputs}
        _write_json_new(case/"native.json",receipt)
    result=_observations(project,case,row,receipt,identity=acceptance["tool_identity"])
    validate_external_result(result,case_id=ident)
    return result


def report(root,output):
    root,saved,source,_=_load(root)
    _,acceptance,jobs=_audited_full(source)
    rows=[]
    for row in saved["cases"]:
        case=root/row["case_id"]
        if not row["prepared"]:
            rows.append({"task_id":row["task_id"],"case_id":row["case_id"],"slot":row["slot"],"status":row["status"],"qualified":False,"qualified_latency_ns":None});continue
        if not (case/"native.json").is_file():
            if not (case/".launch").is_file():
                raise ValueError("Prepared external case has not been attempted")
            rows.append({"task_id":row["task_id"],"case_id":row["case_id"],"slot":row["slot"],"status":"ATTEMPT_INCOMPLETE_NO_NATIVE_RECEIPT",
                         "qualified":False,"qualified_latency_ns":None})
            continue
        receipt=_json(case/"native.json")
        if (receipt.get("executable"),receipt.get("tool_version_output"))!=(acceptance["tool_identity"]["executable"],acceptance["tool_identity"]["version_output"]):
            raise ValueError("External vendor identity differs from original study")
        rows.append(_observations(case/"project",case,row,receipt,identity=acceptance["tool_identity"]))
    attempt_coverage=summarize_external_attempts(saved["cases"],rows)
    paired=[]
    reg=saved["registration"]
    calls=len(reg["variants"])
    for task in reg["task_ids"]:
        external=[row for row in rows if row["task_id"]==task]
        for seed in source["options"]["seeds"]:
            trials=[t for t in jobs[f"s{seed}_ppo_test"] if t["task_id"]==task]
            paired.extend(budget_rows(external,trials,seed=seed,task_id=task,calls=calls))
    summaries=[]
    for budget in range(1,calls+1):
        cells=[r for r in paired if r["budget"]==budget]
        complete=[r for r in cells if r["matched_native_prefix"]]
        full=len(complete)==len(cells)
        summaries.append({"budget":budget,"registered_seed_task_cells":len(cells),
                          "matched_seed_task_cells":len(complete),
                          "matched_distinct_tasks":len({r["task_id"] for r in complete}),
                          "complete_registered_cohort":full,
                          "ppo_win_score_complete_cohort":sum(r["ppo_win_score"] for r in complete)/len(cells) if full else None,
                          "descriptive_available_cell_win_score":sum(r["ppo_win_score"] for r in complete)/len(complete) if complete else None,
                          "available_cells_not_full_cohort":not full})
    output=Path(output).expanduser().absolute()
    output.mkdir(parents=True,exist_ok=False)
    _csv(output/"external_cases.csv",rows)
    _csv(output/"external_vs_ppo_budget.csv",paired)
    _csv(output/"external_budget_summary.csv",summaries)
    result={"schema":SCHEMA,"external_plan_sha256":_sha(root/"external.json"),
            "registered_tasks":len(reg["task_ids"]),"registered_slots":len(rows),
            "external_attempt_coverage":attempt_coverage,
            "qualified_external_slots":sum(r["qualified"] for r in rows),
            "source_full_study_audited":True,"native_calls_by_report":0,
            "reused_external_grid_per_task_not_independent_seeds":True,
            "grid":reg["grid"],"final_budget":calls,"final_budget_summary":summaries[-1],
            "matched_full_budget_comparison_available":reg["grid"] and summaries[-1]["complete_registered_cohort"],
            "external_search_algorithm_reproduced":False,"statistical_superiority_claimed":False,
            "physical_speedup_claimed":False}
    _write_json_new(output/"summary.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True);p.add_argument("--source-plan");p.add_argument("--authorize-calls",type=int)
    p.add_argument("--grid",action="store_true",help="Register ten fixed external design points, matching original budget")
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true");mode.add_argument("--run-case");mode.add_argument("--report")
    a=p.parse_args(argv)
    try:
        if a.prepare:
            if not a.source_plan or a.authorize_calls is not None:raise ValueError("Prepare is source-only; source plan required")
            result=prepare(a.source_plan,a.root,grid=a.grid)
        elif a.run_case:
            if a.grid:raise ValueError("Execution uses registered grid only")
            result=run_case(a.root,a.run_case,a.authorize_calls)
        else:
            if a.authorize_calls is not None or a.grid:raise ValueError("Report is read-only and uses registered grid")
            result=report(a.root,a.report)
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,ImportError) as e:
        print(f"External comparison stopped: {e}",file=sys.stderr);return 2

if __name__=="__main__":
    raise SystemExit(main())
