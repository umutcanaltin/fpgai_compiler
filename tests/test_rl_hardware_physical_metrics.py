"""Shared physical metrics for both registered follow-up paths."""
import pytest
from rl_environment.evaluation.hardware_physical_metrics import physical_metrics


def fixture():
    row={"original_hls_cycles":100,"original_hls_requested_clock_ns":10.,
         "original_qualified_hls_latency_ns":1000.,"clock_ns":8.}
    inv={"returncode":0,"timed_out":False,"duration_seconds":12.,
         "executable":"/tools/vivado","tool_version_output":"Vivado v2023.2"}
    return row,inv


def test_qualified_and_failed_attempt_metrics():
    row,inv=fixture()
    obs=physical_metrics(row,inv,strict=True)
    assert obs["hls_cycles_times_routed_period_ns"]==800.
    assert obs["validated_routed_requested_frequency_mhz"]==125.
    assert obs["vivado_duration_seconds"]==12.
    assert not obs["board_inference_measured"] and not obs["routed_maximum_frequency_proven"]
    obs=physical_metrics(row,{**inv,"returncode":1},strict=False)
    assert obs["hls_cycles_times_routed_period_ns"] is None
    assert obs["validated_routed_requested_frequency_mhz"] is None
    assert obs["original_hls_cycles"]==100 and obs["vivado_returncode"]==1


def test_invalid_original_cycles_period_or_latency():
    row,inv=fixture()
    for field,value in (("original_hls_cycles",True),("original_qualified_hls_latency_ns",5.),
                        ("clock_ns",float("nan")),("original_hls_requested_clock_ns",0)):
        with pytest.raises(ValueError):physical_metrics({**row,field:value},inv,strict=True)
