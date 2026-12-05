"""Bounded original hls4ml default-configuration comparator.

Dense rank-two base-test graphs only: avoids pretending that CNN NCHW
layout or unsupported Gemm import has been verified. Every registered
graph retains its source/conversion/native status. The comparison is
one-shot vs one-shot, not an external optimizer or bit-exact equivalence.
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


def _verify_inventory(project,expected,*,fresh=False):
    for name,digest in expected.items():
        p=project/name
        if not p.resolve().is_relative_to(project.resolve()) or _sha(p)!=digest:
            raise ValueError("External original source or test data changed")
    if fresh and _inventory(project)!=expected:
        raise ValueError("External project already changed or contains unregistered files")


def _registered(source,tasks):
    if source["options"]["profile"]!="full" or source["options"]["clock_regime"]!="fixed":
        raise ValueError("External default reference requires fixed-clock full study")
    base=set(source["registered_analysis"]["primary_test_task_ids"])
    ids=[t.id for t in tasks if t.id in base and source["operator_family_by_task"][t.id]=="dense_matmul"]
    if not ids:raise ValueError("No registered dense base-test graphs")
    default=ArchitectureRequest()
    return {"task_ids":ids,"hls4ml_version":PINNED_HLS4ML_VERSION,
            "precision_bits":default.precision_bits,"integer_bits":default.integer_bits,
            "reuse_factor":1,"backend":"Vitis","io_type":"io_parallel",
            "expected_hls_calls_per_supported_task":1,"source_conversion_failures_retained":True,
            "compare_only_first_source_search_trial":True,
            "full_search_budget_equivalence_claimed":False,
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


def prepare(source_plan,root):
    import hls4ml
    if str(hls4ml.__version__)!=PINNED_HLS4ML_VERSION:
        raise ValueError("Install the pinned original hls4ml release")
    source_plan=Path(source_plan).expanduser().absolute()
    source=_json(source_plan)
    tasks=_rebuild(source)
    registration=_registered(source,tasks)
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
        row={"task_id":task.id,"onnx_sha256":task.onnx_sha256,"samples_sha256":task.samples_sha256,
             "part":task.part,"clock_ns":task.initial_clock_ns,"caps":list(task.resource_caps),
             "max_absolute_error":task.max_absolute_error,"prepared":False}
        try:
            x,y=_reference(task)
            case=root/task.id
            case.mkdir()
            project=case/"project"
            receipt=prepare_baseline(model_path=task.onnx,output_dir=project,
                bits=registration["precision_bits"],integer=registration["integer_bits"],
                reuse_factor=registration["reuse_factor"],part=task.part,
                clock_ns=task.initial_clock_ns,adapt_onnx_names=True)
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
            cases.append({**row,"prepared":True,"status":"SOURCE_READY_NOT_NATIVE",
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
    if _registered(source,tasks)!=saved["registration"]:raise ValueError("External registration changed")
    if [row["task_id"] for row in saved["cases"]]!=saved["registration"]["task_ids"]:
        raise ValueError("External task inventory changed")
    index={t.id:t for t in tasks}
    for row in saved["cases"]:
        t=index[row["task_id"]]
        if (row["onnx_sha256"],row["samples_sha256"],row["part"],row["clock_ns"],row["caps"],row["max_absolute_error"])!=(t.onnx_sha256,t.samples_sha256,t.part,t.initial_clock_ns,list(t.resource_caps),t.max_absolute_error):
            raise ValueError("External task constraints changed")
        if row["prepared"]:
            p=root/t.id/"project"
            _verify_inventory(p,row["project_files_sha256"])
            e1=_json(p/"research_baseline.json")
            reg=saved["registration"]
            if (e1.get("schema")!="fpgai-research/hls4ml-baseline/v2"
                or e1.get("model_sha256")!=t.onnx_sha256
                or e1.get("hls4ml_version")!=reg["hls4ml_version"]
                or e1.get("part")!=t.part or e1.get("clock_ns")!=t.initial_clock_ns
                or e1.get("reuse_factor")!=reg["reuse_factor"]
                or e1.get("precision")!=f"ap_fixed<{reg['precision_bits']},{reg['integer_bits']},AP_RND,AP_SAT>"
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


def _observations(project,case,row,receipt):
    result={"task_id":row["task_id"],"qualified":False,"qualified_latency_ns":None,
            "raw_metrics":None,"numeric_max_absolute_error":None,"timing":None,
            "status":"NATIVE_INVOCATION_NOT_QUALIFIED"}
    _verify_inventory(project,row["project_files_sha256"])
    if (receipt.get("completed_successfully") is not True or receipt.get("timed_out") is not False or receipt["returncode"]!=0
        or not _native_tool_identity(receipt,"vitis_hls")
        or receipt["stdout_sha256"]!=_sha(case/"stdout.log") or receipt["stderr_sha256"]!=_sha(case/"stderr.log")
        or receipt["prepared_files_sha256"]!=row["project_files_sha256"]):
        return result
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
        good=(error<=row["max_absolute_error"] and same_uncertainty and timing["hls_timing_feasible"]
              and cycles is not None and cycles>0 and all(counts[k] is not None and counts[k]<=cap
                   for k,cap in zip(RESOURCE_NAMES,row["caps"])))
        result.update(status="QUALIFIED_MATCHED_EXTERNAL_HLS_ESTIMATE" if good else "OBSERVED_NOT_MATCHED_OR_INFEASIBLE",
                      qualified=bool(good),qualified_latency_ns=cycles*row["clock_ns"] if good else None,
                      raw_metrics=m,numeric_max_absolute_error=error,timing=timing,
                      matched_hls_uncertainty=same_uncertainty)
    except (ValueError,OSError,KeyError,TypeError) as e:
        result.update(status="NATIVE_OUTPUT_NOT_AUDITED",reason=str(e))
    return result


def run_case(root,ident,authorize):
    if type(authorize) is not int or authorize!=1:raise ValueError("Exact one original external HLS call required")
    root,saved,source,_=_load(root)
    row=next((r for r in saved["cases"] if r["task_id"]==ident and r["prepared"]),None)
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
    return _observations(project,case,row,receipt)


def report(root,output):
    root,saved,source,_=_load(root)
    _,acceptance,jobs=_audited_full(source)
    rows=[]
    for row in saved["cases"]:
        case=root/row["task_id"]
        if not row["prepared"]:
            rows.append({"task_id":row["task_id"],"status":row["status"],"qualified":False,"qualified_latency_ns":None});continue
        if not (case/"native.json").is_file():
            if not (case/".launch").is_file():
                raise ValueError("Prepared external case has not been attempted")
            rows.append({"task_id":row["task_id"],"status":"ATTEMPT_INCOMPLETE_NO_NATIVE_RECEIPT",
                         "qualified":False,"qualified_latency_ns":None})
            continue
        receipt=_json(case/"native.json")
        if (receipt.get("executable"),receipt.get("tool_version_output"))!=(acceptance["tool_identity"]["executable"],acceptance["tool_identity"]["version_output"]):
            raise ValueError("External vendor identity differs from original study")
        rows.append(_observations(case/"project",case,row,receipt))
    paired=[]
    for row in rows:
        for seed in source["options"]["seeds"]:
            trial=next(t for t in jobs[f"s{seed}_ppo_test"] if t["task_id"]==row["task_id"] and t["step"]==0)
            eligible=row["status"] in ("QUALIFIED_MATCHED_EXTERNAL_HLS_ESTIMATE","OBSERVED_NOT_MATCHED_OR_INFEASIBLE") and row.get("matched_hls_uncertainty") is True
            a,b=row["qualified_latency_ns"],trial["qualified_latency_ns"]
            paired.append({"task_id":row["task_id"],"seed":seed,"external_status":row["status"],
                           "external_latency_ns":a,"ppo_first_call_latency_ns":b,
                           "matched_external_observation_available":eligible,
                           "conditional_ppo_over_external_latency_ratio":b/a if eligible and a is not None and b is not None else None})
    output=Path(output).expanduser().absolute()
    output.mkdir(parents=True,exist_ok=False)
    _csv(output/"external_cases.csv",rows);_csv(output/"external_vs_ppo_first_call.csv",paired)
    result={"schema":SCHEMA,"external_plan_sha256":_sha(root/"external.json"),
            "registered_tasks":len(rows),"qualified_external_tasks":sum(r["qualified"] for r in rows),
            "source_full_study_audited":True,"native_calls_by_report":0,
            "reused_external_one_shot_per_task_not_independent_seeds":True,
            "external_search_algorithm_reproduced":False,"statistical_superiority_claimed":False,
            "physical_speedup_claimed":False}
    _write_json_new(output/"summary.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True);p.add_argument("--source-plan");p.add_argument("--authorize-calls",type=int)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true");mode.add_argument("--run-case");mode.add_argument("--report")
    a=p.parse_args(argv)
    try:
        if a.prepare:
            if not a.source_plan or a.authorize_calls is not None:raise ValueError("Prepare is source-only; source plan required")
            result=prepare(a.source_plan,a.root)
        elif a.run_case:result=run_case(a.root,a.run_case,a.authorize_calls)
        else:
            if a.authorize_calls is not None:raise ValueError("Report is read-only")
            result=report(a.root,a.report)
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,ImportError) as e:
        print(f"External comparison stopped: {e}",file=sys.stderr);return 2

if __name__=="__main__":
    raise SystemExit(main())
