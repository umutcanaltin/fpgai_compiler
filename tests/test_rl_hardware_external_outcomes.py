"""External process integrity, negative results and cohort admission."""
import pytest
from rl_environment.evaluation.hardware_external_grid import QUALIFIED,INFEASIBLE,comparable
from rl_environment.evaluation.hardware_external_outcomes import (
    FAILED_ATTEMPT,INCOMPARABLE,validate_external_attempt,validate_external_result,summarize_external_attempts)


def fixture():
    identity={"executable":"/tools/vitis_hls","version_output":"Vitis HLS 2023.2"}
    hashes={"model.cpp":"m"}
    inv={"tool":"vitis_hls","executable":identity["executable"],"tool_version_output":identity["version_output"],
         "prepared_files_sha256":hashes,"stdout_sha256":"o","stderr_sha256":"e","duration_seconds":2.,
         "returncode":-9,"timed_out":True,"completed_successfully":False,"original_outputs_sha256":{}}
    return inv,dict(prepared_hashes=hashes,stdout_hash="o",stderr_hash="e",identity=identity)


def test_failed_process_requires_matching_original_provenance():
    inv,kw=fixture()
    assert validate_external_attempt(inv,**kw)==FAILED_ATTEMPT
    assert validate_external_attempt({**inv,"returncode":1,"timed_out":False},**kw)==FAILED_ATTEMPT
    assert validate_external_attempt({**inv,"returncode":0,"timed_out":False,"completed_successfully":True},**kw)=="COMPLETED_PROCESS_REQUIRES_NATIVE_OUTPUT_AUDIT"
    for field,value in (("stdout_sha256","other"),("returncode",True),("completed_successfully",True),
                        ("duration_seconds",float("nan")),("original_outputs_sha256",{"unexpected":"hash"})):
        with pytest.raises(ValueError):validate_external_attempt({**inv,field:value},**kw)


def test_cohort_counts_failed_and_incomparable_but_not_matched():
    reg=[dict(task_id="a",case_id=str(i),slot=i,prepared=i!=4,status="UNAVAILABLE") for i in range(5)]
    rows=[dict(task_id="a",case_id=str(i),slot=i,status=status,qualified=status==QUALIFIED,
               qualified_latency_ns=5. if status==QUALIFIED else None)
          for i,status in enumerate((QUALIFIED,INFEASIBLE,FAILED_ATTEMPT,INCOMPARABLE,"UNAVAILABLE"))]
    counts=summarize_external_attempts(reg,rows)
    assert counts["audited_prepared_attempts"]==4 and counts["matched_qor_slots"]==2
    assert counts["failed_process_attempts"]==1 and not comparable(rows[2])
    assert counts["source_unavailable_slots"]==1
    with pytest.raises(ValueError):summarize_external_attempts(reg,rows[:-1])
    bad=[dict(r) for r in rows];bad[2]["status"]="NATIVE_OUTPUT_NOT_AUDITED"
    with pytest.raises(ValueError):summarize_external_attempts(reg,bad)
    with pytest.raises(ValueError):validate_external_result(rows[0],case_id="wrong")
