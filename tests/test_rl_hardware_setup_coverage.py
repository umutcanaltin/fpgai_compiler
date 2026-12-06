"""Pure prospective budget/coverage tests; no compiler or vendor tools."""
import pytest
from rl_environment.evaluation.hardware_setup_coverage import coverage, validate_comprehensive


def fixture(ready=100):
    def row(regime):
        return {"clock_regime":regime,"smoke_calls":160,"full_calls":61000,
                "separate_reference_native_calls":20,"separate_max_vivado_calls":12,
                "supplemental_studies":{"device_transfer":{"target_smoke_calls":160,"target_evaluation_calls":3000}}}
    fixed,search=row("fixed"),row("search")
    fixed["supplemental_studies"]["external_hls4ml"]={"max_native_calls":100,"prepared_native_calls":ready}
    return [fixed,search]


def test_complete_registration_budgets_are_separate():
    result=coverage(fixture(),trained=True,comprehensive=True)
    assert result["all_comprehensive_studies_registered"]
    assert result["maximum_registered_hls_calls"]==128780
    assert result["separate_max_vivado_calls"]==24
    assert result["comprehensive_source_registration_without_known_coverage_blockers"]
    assert not result["native_qualification_proven"] and not result["training_authorized"]


def test_unavailable_external_slots_not_a_complete_source_cohort():
    result=coverage(fixture(70),trained=True,comprehensive=True)
    assert result["all_comprehensive_studies_registered"]
    assert result["maximum_registered_hls_calls"]==128780
    assert result["external_source_ready_budget_upper_bound"]==128750
    assert result["source_coverage_blockers"][0]["unavailable_source_slots"]==30
    assert not result["comprehensive_source_registration_without_known_coverage_blockers"]


def test_complete_protocol_cannot_silently_omit_inputs():
    options=dict(enabled=True,regimes=["fixed","search"],seeds=list(range(5)),
                 trained=True,transfer_target={"explicit":True},external=True)
    validate_comprehensive(**options)
    for change in ({"regimes":["fixed"]},{"seeds":[1,2,3]},{"trained":False},
                   {"transfer_target":None},{"external":False}):
        with pytest.raises(ValueError):validate_comprehensive(**{**options,**change})
    with pytest.raises(ValueError):coverage(fixture()[:1],trained=True,comprehensive=True)
