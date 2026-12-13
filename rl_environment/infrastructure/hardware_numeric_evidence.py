"""Distinguish a measured numerical rejection from absent CSim evidence.

The summary receipt must already have been attributed to the same original
vendor invocation and full prepared testbench by summarize_case. This helper
does not authenticate files; native audit and the live policy replay do that.
"""
from math import isfinite


def confirmed_numerical_rejection(receipt, tolerance, *, samples, outputs):
    if not isinstance(receipt, dict) or receipt.get("passed") is not False:
        return False
    if receipt.get("marker") != "FPGAI_CSIM_STATUS=failed":
        return False
    if receipt.get("source") not in (
        "logs/vitis.stdout.log",
        "fpgai_hls_project/solution1/csim/report/fpgai_model_csim.log",
        "fpgai_hls_project/solution1/csim/build/csim_results.log",
    ):
        return False
    if (type(samples) is not int or samples <= 0 or type(outputs) is not int or outputs <= 0
            or type(receipt.get("samples")) is not int or receipt["samples"] != samples
            or type(receipt.get("outputs_per_sample")) is not int or receipt["outputs_per_sample"] != outputs):
        return False
    failures = receipt.get("failures")
    error = receipt.get("max_absolute_error")
    rmse = receipt.get("rmse")
    cosine = receipt.get("cosine")
    return (type(failures) is int and 0 < failures <= samples * outputs
            and type(tolerance) in (int, float) and isfinite(tolerance) and tolerance >= 0
            and type(error) in (int, float) and isfinite(error) and error > tolerance
            and type(rmse) in (int, float) and isfinite(rmse) and 0 <= rmse <= error
            and type(cosine) in (int, float) and isfinite(cosine) and -1.000001 <= cosine <= 1.000001)


def audited_numerical_rejection(audit, *, tolerance=None, samples=None):
    if not isinstance(audit, dict) or audit.get("qualified") is not False or audit.get("csim_passed") is not False:
        return False
    evidence = audit.get("numerical_rejection_evidence")
    if not isinstance(evidence, dict):
        return False
    receipt = evidence.get("csim_receipt")
    bound = evidence.get("numerical_tolerance")
    n = evidence.get("prepared_samples")
    out = evidence.get("prepared_outputs_per_sample")
    if (tolerance is not None and bound != tolerance) or (samples is not None and n != samples):
        return False
    return (confirmed_numerical_rejection(receipt, bound, samples=n, outputs=out)
            and audit.get("csim_max_absolute_error") == receipt["max_absolute_error"]
            and "REFERENCE_NUMERICAL_ERROR_MISSING_OR_EXCEEDED" in (audit.get("gate_failures") or [])
            and "ORIGINAL_NATIVE_E3_CSIM_SOURCE_NOT_QUALIFIED" not in (audit.get("gate_failures") or []))
