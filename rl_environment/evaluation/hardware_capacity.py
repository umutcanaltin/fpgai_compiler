"""Paper endpoint calculations from matched, original-audited report rows."""
from math import isfinite


def smoke_projection(case_sizes, durations, remaining_calls, *, free_bytes):
    """Descriptive serial vendor time/storage extrapolation, not a guarantee."""
    if type(remaining_calls) is not int or remaining_calls < 0:
        raise ValueError("Nonnegative remaining budget required")
    if type(free_bytes) is not int or free_bytes < 0:
        raise ValueError("Nonnegative free storage required")
    if not case_sizes or len(case_sizes) != len(durations):
        raise ValueError("Complete original smoke size/duration cohort required")
    if any(type(x) is not int or x <= 0 for x in case_sizes):
        raise ValueError("Positive original case sizes required")
    if any(type(x) not in (float,int) or not isfinite(x) or x < 0 for x in durations):
        raise ValueError("Finite original recorded vendor durations required")
    mean_size = sum(case_sizes)/len(case_sizes)
    mean_seconds = sum(durations)/len(durations)
    floor = (3*max(case_sizes)*remaining_calls+1)//2 + (1024**3 if remaining_calls else 0)
    return {"remaining_fresh_native_calls":remaining_calls,
            "smoke_cases":len(case_sizes),
            "smoke_mean_case_bytes":mean_size,"smoke_largest_case_bytes":max(case_sizes),
            "smoke_mean_vendor_seconds":mean_seconds,
            "projected_case_bytes_at_smoke_mean":mean_size*remaining_calls,
            "projected_serial_vendor_seconds_at_smoke_mean":mean_seconds*remaining_calls,
            "conservative_smoke_based_free_bytes_floor":floor,"free_bytes":free_bytes,
            "floor_fits_current_free_storage":free_bytes>=floor,
            "excludes_incomplete_job_budget":True,
            "excludes_python_audits_version_probes_and_physical_tools":True,
            "not_a_runtime_or_storage_guarantee":True}


def cohort_projection(measurements,budgets,*,free_bytes,tool):
    """Combine disjoint audited smoke cohorts on one destination volume.

    The reserve is applied once to the whole campaign, not once per arm.
    No throughput, wall-clock, compression or cleanup assumptions.
    """
    if tool not in ("vitis_hls","vivado") or not budgets or set(measurements)!=set(budgets):
        raise ValueError("Complete matching smoke and budget groups required")
    groups={}
    for name in sorted(budgets):
        pairs=measurements[name]
        projected=smoke_projection([p[0] for p in pairs],[p[1] for p in pairs],budgets[name],free_bytes=free_bytes)
        # The generic cohort may be a registered upper bound, not fresh-only,
        # and may itself contain Vivado measurements. Avoid inherited labels.
        for field in ("remaining_fresh_native_calls","excludes_incomplete_job_budget","excludes_python_audits_version_probes_and_physical_tools"):
            projected.pop(field)
        groups[name]={**projected,"projected_native_calls":budgets[name]}
    total=sum(budgets.values())
    floor=sum((3*v["smoke_largest_case_bytes"]*budgets[k]+1)//2 for k,v in groups.items())+(1024**3 if total else 0)
    return {"tool":tool,"cohorts":groups,"projected_native_calls":total,
            "projected_case_bytes_at_smoke_mean":sum(v["projected_case_bytes_at_smoke_mean"] for v in groups.values()),
            "projected_serial_vendor_seconds_at_smoke_mean":sum(v["projected_serial_vendor_seconds_at_smoke_mean"] for v in groups.values()),
            "conservative_combined_free_bytes_floor":floor,"free_bytes":free_bytes,
            "combined_floor_fits_current_free_storage":free_bytes>=floor,
            "native_calls_by_projection":0,"not_a_runtime_or_storage_guarantee":True,
            "excludes_python_policy_source_compile_and_audit_cost":True,"assumes_serial_vendor_execution":True}


def prospective_remaining(rows):
    """An inventory-based upper bound, not audited admission to execute."""
    ids=[r["id"] for r in rows]
    if not ids or len(ids)!=len(set(ids)):raise ValueError("Unique nonempty budget inventory required")
    upper=0;unknown=[];partial=[];fresh=0
    for row in rows:
        registered=row["native_calls"];remaining=row["remaining_native_calls"];status=row["status"]
        if type(registered) is not int or registered<=0:raise ValueError("Invalid registered budget")
        if remaining is None:
            if status!="BLOCKED_PARTIAL_OR_UNSAFE":raise ValueError("Unknown budget outside blocked inventory")
            unknown.append(row["id"]);upper+=registered
        else:
            if type(remaining) is not int or not 0<=remaining<=registered:raise ValueError("Invalid remaining inventory")
            if status=="FRESH" and remaining==registered:fresh+=registered
            elif status=="COMPLETE_INVENTORY_REQUIRES_AUDIT" and remaining==0:pass
            elif status=="PREFIX_REQUIRES_AUDIT" and 0<remaining<=registered:partial.append(row["id"])
            elif status=="FINAL_CHECKPOINT_RECOVERY_REQUIRED" and remaining==0:partial.append(row["id"])
            else:raise ValueError("Inconsistent remaining budget inventory")
            upper+=remaining
    return {"remaining_calls_upper_bound_if_original_inventory_audits":upper,
            "fresh_job_calls":fresh,"partial_jobs_require_explicit_recovery":partial,
            "unknown_partial_jobs_counted_at_registered_maximum":unknown,"inventory_is_not_independent_audit":True,
            "phase_authorization_available_from_inventory":not partial and not unknown}
