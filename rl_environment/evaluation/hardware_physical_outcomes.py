"""Authenticated unsuccessful Vivado attempts are not routed E4 evidence."""
from math import isfinite

FAILED_ATTEMPT="AUDITED_VIVADO_ATTEMPT_FAILED_NO_E4"
AUDITED_ATTEMPT_STATUSES=frozenset(("STRICT_CLEAN_DRC_OOC_E4","ROUTED_OBSERVATION_NOT_STRICT_E4",FAILED_ATTEMPT))


def validate_attempt(inv,*,sources,logs,reports,inventory,cwd):
    """Match actual immutable source/report/log hashes before classification."""
    if (inv.get("schema")!="fpgai-research/vendor-invocation/v1" or inv.get("tool")!="vivado"
            or inv.get("cwd")!=cwd or inv.get("argv",[None])[1:]!=["-mode","batch","-source","run_vivado.tcl","-notrace"]
            or inv.get("script_sha256")!=sources["tcl"] or inv.get("source_sha256")!=sources["model_cpp"]
            or inv.get("testbench_sha256")!=sources["testbench_cpp"]
            or inv.get("input_hashes_before_execution")!=sources or inv.get("input_hashes_after_execution")!=sources
            or inv.get("inputs_stable_during_execution") is not True
            or inv.get("rtl_input_sha256")!=inventory["rtl_sha256"] or inv.get("rom_input_sha256")!=inventory["rom_sha256"]
            or inv.get("rom_inputs_stable_during_execution") is not True
            or inv.get("staged_rom_inputs_stable_during_execution") is not True
            or inv.get("stdout_sha256")!=logs["stdout"] or inv.get("stderr_sha256")!=logs["stderr"]
            or inv.get("fresh_report_sha256")!=reports):
        raise ValueError("Original Vivado attempt provenance differs")
    duration=inv.get("duration_seconds")
    if type(duration) not in (int,float) or not isfinite(duration) or duration<0:
        raise ValueError("Invalid original Vivado duration")
    code=inv.get("returncode");timeout=inv.get("timed_out")
    if timeout is False and type(code) is int and code==0 and inv.get("completed_successfully") is True:
        return "COMPLETED_PROCESS_REQUIRES_E4_AUDIT"
    if inv.get("completed_successfully") is False and ((timeout is True and code is None)
            or (timeout is False and type(code) is int and code!=0)):
        return FAILED_ATTEMPT
    raise ValueError("Contradictory original Vivado process outcome")
