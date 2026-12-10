"""Paper-wide derived CSVs from the existing independently audited reports.

No metric is imputed and no claim is inferred from a missing result.
"""
import csv
import json
from pathlib import Path


def csv_new(path,rows,*,fields=None):
    rows=list(rows)
    columns=list(fields) if fields is not None else sorted({k for r in rows for k in r})
    with Path(path).open("x",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=columns)
        if columns:
            writer.writeheader()
            for row in rows:
                writer.writerow({k:json.dumps(v,sort_keys=True,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def physical_rows(stage,result,prepared):
    """Join original preparation and independently audited observations by ID."""
    cases=prepared["physical_cases"];observed=result["physical"]
    original={r["id"]:r for r in cases};by_id={r["id"]:r for r in observed}
    if len(original)!=len(cases) or len(by_id)!=len(observed) or set(original)!=set(by_id):
        raise ValueError("Physical table must cover every original registered selection")
    rows=[]
    for ident,row in original.items():
        obs=by_id[ident];strict=obs["strict_clean_DRC_E4"]
        if type(strict) is not bool:raise ValueError("Invalid physical qualification")
        if strict and (not row["prepared"] or obs["status"]!="STRICT_CLEAN_DRC_OOC_E4" or obs["requested_clock_ns"]!=row["clock_ns"]):
            raise ValueError("Original qualified physical selection differs")
        report=obs.get("physical_report",{});timing=obs.get("internal_timing",{})
        utilization=report.get("utilization",{});drc=report.get("drc",{})
        values={"stage":stage,"case_id":ident,"task_id":row["task_id"],"method":row["method"],
                "part":row["part"],"source_prepared":row["prepared"],"status":obs["status"],
                "strict_internal_route_qualified":strict,
                "original_hls_cycles":row.get("original_hls_cycles"),
                "original_hls_requested_clock_ns":row.get("original_hls_requested_clock_ns"),
                "original_qualified_hls_latency_ns":row.get("original_qualified_hls_latency_ns"),
                "requested_routed_clock_ns":row.get("clock_ns"),
                "validated_routed_requested_frequency_mhz":obs.get("validated_routed_requested_frequency_mhz") if strict else None,
                "hls_cycles_times_routed_period_ns_estimate":obs.get("hls_cycles_times_routed_period_ns") if strict else None,
                "routed_nets_complete":report.get("routed_nets_complete"),"internal_timing_met":timing.get("internal_timing_met"),
                "drc_summary_verified":drc.get("summary_verified"),"drc_violations":drc.get("violations"),
                "vivado_returncode":obs.get("vivado_returncode"),"vivado_timed_out":obs.get("vivado_timed_out"),
                "vivado_duration_seconds":obs.get("vivado_duration_seconds"),
                "vivado_executable":obs.get("vivado_identity",{}).get("executable"),
                "vivado_version":obs.get("vivado_identity",{}).get("version"),
                "original_vivado_invocation_sha256":obs.get("original_invocation_sha256"),
                "board_latency_measured":False,"global_max_frequency_proven":False}
        for resource in ("lut","ff","dsp","bram"):values[resource]=utilization.get(resource)
        for group in ("setup","hold","pulse_width"):
            metrics=timing.get("metrics",{}).get(group,{})
            for name in ("worst_slack_ns","total_negative_slack_ns","failing_endpoints","total_endpoints"):
                values[f"{group}_{name}"]=metrics.get(name)
        rows.append(values)
    sweeps=[{"stage":stage,**r} for r in result["routed_clock_sweep"]]
    refs=[]
    for row in result.get("reference",[]):
        if row["status"]!="AUDITED_REFERENCE":raise ValueError("Reference table requires audited original observations")
        refs.append({"stage":stage,"task_id":row["task_id"],"status":row["status"],"qualified":row["qualified"],
                     "qualified_hls_latency_ns":row["qualified_latency_ns"],"included_in_learning_budget":False})
    return rows,sweeps,refs


def evidence_rows(questions,artifacts):
    rows=[]
    for q in questions:
        if not q["result_stages"]:
            rows.append({"research_question":q["id"],"question":q["question"],"status":q["status"],
                         "interpretation_limit":q["interpretation_limit"],"stage":None,"file":None})
        for stage in q["result_stages"]:
            a=artifacts[stage]
            files=[a["stage_result"],*("reports/"+rel for rel in sorted(a["original_report_artifacts"]))]
            for file in files:
                rows.append({"research_question":q["id"],"question":q["question"],"status":q["status"],
                             "interpretation_limit":q["interpretation_limit"],"stage":stage,"file":file,
                             "stage_limitations":a["limitations"]})
    return rows


def stage_budget_rows(schedule,complete):
    return [{"stage":s["id"],"block":s["block"],"mode":s["mode"],"registered_hls_max":s["max_hls_calls"],
             "registered_vivado_max":s["max_vivado_calls"],"original_hls_authorization":complete[s["id"]]["authorized_hls_calls"],
             "original_vivado_authorization":complete[s["id"]]["authorized_vivado_calls"],
             "zero_call_reconciliation":complete[s["id"]].get("zero_call_reconciliation",False),
             "limitations":complete[s["id"]]["limitations"],"authorization_is_not_actual_measured_calls":True}
            for s in schedule["stages"]]
