"""CPU-only tests of strict numerical rejection admission (not native results)."""
import pytest
from rl_environment.infrastructure.hardware_numeric_evidence import (
    confirmed_numerical_rejection, audited_numerical_rejection,
)


def receipt():
    # Representative recorded rejection shape; no vendor claims by fixture.
    return {"passed":False,"marker":"FPGAI_CSIM_STATUS=failed",
            "source":"logs/vitis.stdout.log","samples":8,"outputs_per_sample":3,
            "cosine":0.0,"rmse":.059,"max_absolute_error":.117,"failures":2}


def audit():
    return {"qualified":False,"csim_passed":False,"csim_max_absolute_error":.117,
            "gate_failures":["REFERENCE_NUMERICAL_ERROR_MISSING_OR_EXCEEDED"],
            "numerical_rejection_evidence":{"csim_receipt":receipt(),
                "numerical_tolerance":.1,"prepared_samples":8,"prepared_outputs_per_sample":3}}


def test_complete_numeric_failure_is_observed_rejection():
    assert confirmed_numerical_rejection(receipt(),.1,samples=8,outputs=3)
    assert audited_numerical_rejection(audit(),tolerance=.1,samples=8)


@pytest.mark.parametrize("changes",[
    {"passed":True},{"marker":None},{"source":"unattested.log"},{"samples":7},
    {"outputs_per_sample":0},{"failures":0},{"failures":True},{"failures":25},
    {"max_absolute_error":.09},{"max_absolute_error":float("inf")},
    {"rmse":float("nan")},{"rmse":.2},{"cosine":2.},
])
def test_incomplete_or_contradictory_rejection_is_not_feedback(changes):
    assert not confirmed_numerical_rejection({**receipt(),**changes},.1,samples=8,outputs=3)


def test_wrong_tolerance_or_source_or_positive_label_refused():
    a=audit()
    assert not audited_numerical_rejection(a,tolerance=.2)
    assert not audited_numerical_rejection(a,samples=9)
    assert not audited_numerical_rejection({**a,"qualified":True})
    assert not audited_numerical_rejection({**a,"csim_max_absolute_error":.2})
    assert not audited_numerical_rejection({**a,"numerical_rejection_evidence":None})
    assert not audited_numerical_rejection({**a,"gate_failures":a["gate_failures"]+["ORIGINAL_NATIVE_E3_CSIM_SOURCE_NOT_QUALIFIED"]})
