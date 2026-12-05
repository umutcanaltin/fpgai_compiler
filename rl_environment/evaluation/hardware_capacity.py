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
