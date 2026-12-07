"""Synthetic Vivado-format fixtures only; not routed evidence."""
import pytest
from fpgai_research.toolchains.vivado.strict_timing import parse_internal_timing
from fpgai_research.toolchains.vivado.project import make_vivado_tcl

REPORT="""1. checking no_clock (0)
2. checking multiple_clock (0)
3. checking generated_clocks (0)
4. checking unconstrained_internal_endpoints (0)
5. checking loops (0)
6. checking latch_loops (0)
7. checking constant_clock (0)
8. checking pulse_width_clock (1)
9. checking no_input_delay (4)
10. checking no_output_delay (3)
11. checking partial_input_delay (0)
12. checking partial_output_delay (0)
| Design Timing Summary
WNS(ns) TNS(ns) TNS Failing Endpoints TNS Total Endpoints WHS(ns) THS(ns) THS Failing Endpoints THS Total Endpoints WPWS(ns) TPWS(ns) TPWS Failing Endpoints TPWS Total Endpoints
------- ------- ------- -------
0.123 0.000 0 200 0.040 0.000 0 200 1.500 0.000 0 80
| Clock Summary
FPGAI_OOC_CLOCK_V1 1 1 research_clock 10.000
"""

def test_full_internal_timing_and_clock():
    result=parse_internal_timing(REPORT,requested_period_ns=10.)
    assert result["internal_timing_met"]
    assert not result["board_timing_qualified"]
    assert result["check_timing_counts"]["no_input_delay"]==4
    prefix=REPORT.split("| Design Timing Summary")[0]
    assert parse_internal_timing(prefix+REPORT,requested_period_ns=10.)["internal_timing_met"]
    with pytest.raises(ValueError,match="conflicting"):parse_internal_timing(prefix.replace("no_clock (0)","no_clock (1)")+REPORT,requested_period_ns=10.)
    for change in (REPORT.replace("0.040 0.000 0 200","-0.040 -0.040 1 200"),
                   REPORT.replace("1.500 0.000 0 80","-0.500 -0.500 1 80"),
                   REPORT.replace("no_clock (0)","no_clock (1)"),
                   REPORT.replace("unconstrained_internal_endpoints (0)","unconstrained_internal_endpoints (3)"),
                   REPORT.replace("1 1 research_clock","2 1 research_clock")):
        assert not parse_internal_timing(change,requested_period_ns=10.)["internal_timing_met"]
    assert not parse_internal_timing(REPORT,requested_period_ns=9.)["internal_timing_met"]

def test_missing_or_ambiguous_evidence():
    for text in (REPORT.replace("1.500 0.000 0 80","N/A N/A 0 0"),
                 REPORT.replace("6. checking latch_loops (0)",""),
                 REPORT.replace("FPGAI_OOC_CLOCK_V1 1 1 research_clock 10.000",""),
                 REPORT.replace("0 80","0 0")):
        with pytest.raises(ValueError):parse_internal_timing(text,requested_period_ns=10.)

def test_prospective_script_legacy_unchanged():
    old=make_vivado_tcl(clock_ns=10.)
    strict=make_vivado_tcl(clock_ns=10.,strict_internal_timing=True)
    assert "FPGAI_OOC_CLOCK_V1" not in old
    assert "-delay_type min_max -check_timing_verbose -report_unconstrained" in strict
    assert "get_property PERIOD" in strict
    assert "set_false_path" not in strict
