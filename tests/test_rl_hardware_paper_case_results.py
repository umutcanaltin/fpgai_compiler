"""Original case-result admission fixtures."""
import pytest
from rl_environment.evaluation.hardware_paper_campaign import validate_case_result

def test_case_cohorts_preserve_negative_results_but_require_exact_ids():
    stage={"id":"search.hybrid_physical.full.route","mode":"case"}
    a={"id":"a","status":"STRICT_CLEAN_DRC_OOC_E4"}
    b={"id":"b","status":"ROUTED_OBSERVATION_NOT_STRICT_E4"}
    validate_case_result(stage,{"completed_cases":[a,b]},["a","b"])
    validate_case_result(stage,a,["a"])
    validate_case_result(stage,{"status":"NO_PREPARED_CASES_NO_NATIVE_CALL"},[])
    for rows in ([a],[a,a],[a,{**b,"status":"NOT_AUDITED"}]):
        with pytest.raises(ValueError):validate_case_result(stage,{"completed_cases":rows},["a","b"])
    ref={"id":"fixed.followup.reference","mode":"case"}
    validate_case_result(ref,{"task_id":"a","status":"AUDITED_REFERENCE","qualified":False},["a"])
