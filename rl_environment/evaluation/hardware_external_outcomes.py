"""Independent external process accounting, separate from design qualification."""
from math import isfinite
from .hardware_external_grid import QUALIFIED,INFEASIBLE,comparable

FAILED_ATTEMPT="AUDITED_EXTERNAL_ATTEMPT_FAILED_NO_COMPARABLE_QOR"
INCOMPARABLE="NATIVE_OBSERVATION_INCOMPARABLE"
AUDITED_EXTERNAL_STATUSES=frozenset((QUALIFIED,INFEASIBLE,INCOMPARABLE,FAILED_ATTEMPT))


def validate_external_attempt(receipt,*,prepared_hashes,stdout_hash,stderr_hash,identity):
    """Match immutable preparation and invocation logs before classifying a process."""
    if (receipt.get("tool")!="vitis_hls"
            or receipt.get("executable")!=identity["executable"]
            or receipt.get("tool_version_output")!=identity["version_output"]
            or receipt.get("prepared_files_sha256")!=prepared_hashes
            or receipt.get("stdout_sha256")!=stdout_hash
            or receipt.get("stderr_sha256")!=stderr_hash):
        raise ValueError("Original external attempt provenance differs")
    duration=receipt.get("duration_seconds")
    code=receipt.get("returncode");timeout=receipt.get("timed_out");success=receipt.get("completed_successfully")
    if (type(duration) not in (int,float) or not isfinite(duration) or duration<0
            or type(code) is not int or type(timeout) is not bool or type(success) is not bool
            or success!=(code==0 and not timeout)):
        raise ValueError("Contradictory original external process outcome")
    outputs=receipt.get("original_outputs_sha256")
    if not isinstance(outputs,dict):raise ValueError("Missing original external output inventory")
    if not success:
        if outputs:raise ValueError("Failed external process cannot attest successful output inventory")
        return FAILED_ATTEMPT
    return "COMPLETED_PROCESS_REQUIRES_NATIVE_OUTPUT_AUDIT"


def validate_external_result(result,*,case_id):
    """Require a genuine audited attempt; unmatched QoR remains unmatched."""
    if result.get("case_id")!=case_id or result.get("status") not in AUDITED_EXTERNAL_STATUSES:
        raise ValueError("Original external case missing or not independently audited")
    comparable(result)
    return result["status"]


def summarize_external_attempts(registration,rows):
    """Retain every prospective slot without promoting failures to infeasibility."""
    by_id={r["case_id"]:r for r in rows}
    expected={r["case_id"] for r in registration}
    if len(expected)!=len(registration) or len(by_id)!=len(rows) or set(by_id)!=expected:
        raise ValueError("External result inventory differs from registration")
    counts={"registered_slots":len(registration),"prepared_slots":0,"source_unavailable_slots":0,
            "audited_prepared_attempts":0,"failed_process_attempts":0,"audited_incomparable_slots":0,
            "matched_qor_slots":0}
    for reg in registration:
        row=by_id[reg["case_id"]]
        if (row["task_id"],row["slot"])!=(reg["task_id"],reg["slot"]):
            raise ValueError("External result differs from original task or slot")
        if not reg["prepared"]:
            if row["status"]!=reg["status"] or comparable(row):
                raise ValueError("Unavailable external slot disposition changed")
            counts["source_unavailable_slots"]+=1
            continue
        counts["prepared_slots"]+=1
        status=validate_external_result(row,case_id=reg["case_id"])
        counts["audited_prepared_attempts"]+=1
        counts["failed_process_attempts"]+=int(status==FAILED_ATTEMPT)
        counts["audited_incomparable_slots"]+=int(status==INCOMPARABLE)
        counts["matched_qor_slots"]+=int(comparable(row))
    return {**counts,"all_prepared_attempts_audited":True,
            "failed_process_is_not_design_infeasibility":True}
