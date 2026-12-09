"""Original receipt-shaped physical attempt fixtures; no vendor evidence."""
import pytest
from rl_environment.evaluation.hardware_physical_outcomes import validate_attempt,FAILED_ATTEMPT


def fixture():
    sources={"tcl":"t","model_cpp":"m","testbench_cpp":"b"};logs={"stdout":"o","stderr":"e"}
    inventory={"rtl_sha256":{"top.v":"v"},"rom_sha256":{}}
    inv={"schema":"fpgai-research/vendor-invocation/v1","tool":"vivado","cwd":"/fixture/vivado",
        "argv":["/fixture/bin/vivado","-mode","batch","-source","run_vivado.tcl","-notrace"],
        "script_sha256":"t","source_sha256":"m","testbench_sha256":"b",
        "input_hashes_before_execution":sources,"input_hashes_after_execution":sources,
        "inputs_stable_during_execution":True,"rtl_input_sha256":inventory["rtl_sha256"],
        "rom_input_sha256":{},"rom_inputs_stable_during_execution":True,"staged_rom_inputs_stable_during_execution":True,
        "stdout_sha256":"o","stderr_sha256":"e","fresh_report_sha256":{},"duration_seconds":3.,
        "returncode":1,"timed_out":False,"completed_successfully":False}
    return inv,dict(sources=sources,logs=logs,reports={},inventory=inventory,cwd="/fixture/vivado")


def test_failed_original_attempt_is_not_a_qualified_route():
    inv,kw=fixture()
    assert validate_attempt(inv,**kw)==FAILED_ATTEMPT
    assert validate_attempt({**inv,"returncode":None,"timed_out":True},**kw)==FAILED_ATTEMPT
    assert validate_attempt({**inv,"returncode":0,"completed_successfully":True},**kw)=="COMPLETED_PROCESS_REQUIRES_E4_AUDIT"
    with pytest.raises(ValueError):validate_attempt({**inv,"returncode":0},**kw)


def test_failed_attempt_does_not_weaken_attestation():
    inv,kw=fixture()
    for key,value in (("stdout_sha256","other"),("inputs_stable_during_execution",False),
                      ("fresh_report_sha256",{"route_status.rpt":"unknown"}),("cwd","/other"),
                      ("duration_seconds",float("nan")),("timed_out",True),("returncode",True)):
        with pytest.raises(ValueError):validate_attempt({**inv,key:value},**kw)
