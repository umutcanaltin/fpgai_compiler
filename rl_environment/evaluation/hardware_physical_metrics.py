"""Common routed observation metrics for original and hybrid follow-up."""
from math import isclose,isfinite


def physical_metrics(row,inv,*,strict):
    """Report only qualified derived latency, never measured board inference."""
    cycles=row["original_hls_cycles"]
    original=row["original_hls_requested_clock_ns"]
    latency=row["original_qualified_hls_latency_ns"]
    period=row["clock_ns"]
    if (type(strict) is not bool or type(cycles) is not int or cycles<1
            or any(type(x) not in (int,float) or not isfinite(x) or x<=0 for x in (original,latency,period))
            or not isclose(latency,cycles*original,rel_tol=1e-10,abs_tol=1e-8)):
        raise ValueError("Selected original HLS cycles and latency disagree")
    return {"original_hls_cycles":cycles,"original_hls_estimated_latency_ns":latency,
            "original_hls_requested_clock_ns":original,"requested_clock_ns":period,
            "validated_routed_requested_frequency_mhz":1000./period if strict else None,
            "hls_cycles_times_routed_period_ns":cycles*period if strict else None,
            "vivado_returncode":inv["returncode"],"vivado_timed_out":inv["timed_out"],
            "vivado_duration_seconds":inv["duration_seconds"],
            "vivado_identity":{"executable":inv["executable"],"version":inv["tool_version_output"]},
            "routed_maximum_frequency_proven":False,"board_inference_measured":False}
