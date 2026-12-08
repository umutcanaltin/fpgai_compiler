"""CPU-only conservative cohort capacity fixtures."""
import pytest
from rl_environment.evaluation.hardware_capacity import cohort_projection,prospective_remaining


def test_separate_smoke_cohorts_and_combined_disk_floor():
    result=cohort_projection({"train":[(100,2.),(200,4.)],"eval":[(1000,10.)]},
        {"train":10,"eval":20},free_bytes=1024**3+33000,tool="vitis_hls")
    assert result["projected_native_calls"]==30
    assert result["projected_case_bytes_at_smoke_mean"]==21500
    assert result["projected_serial_vendor_seconds_at_smoke_mean"]==230
    assert result["conservative_combined_free_bytes_floor"]==1024**3+33000
    assert result["combined_floor_fits_current_free_storage"]
    with pytest.raises(ValueError):cohort_projection({"train":[(100,None)]},{"train":1},free_bytes=0,tool="vitis_hls")
    with pytest.raises(ValueError):cohort_projection({"train":[(100,2.)]},{"eval":1},free_bytes=0,tool="vitis_hls")


def test_unknown_partial_is_not_fresh_or_authorized():
    rows=[dict(id="fresh",native_calls=10,remaining_native_calls=10,status="FRESH"),
          dict(id="done",native_calls=20,remaining_native_calls=0,status="COMPLETE_INVENTORY_REQUIRES_AUDIT"),
          dict(id="prefix",native_calls=30,remaining_native_calls=15,status="PREFIX_REQUIRES_AUDIT"),
          dict(id="blocked",native_calls=40,remaining_native_calls=None,status="BLOCKED_PARTIAL_OR_UNSAFE")]
    result=prospective_remaining(rows)
    assert result["remaining_calls_upper_bound_if_original_inventory_audits"]==65
    assert result["fresh_job_calls"]==10
    assert not result["phase_authorization_available_from_inventory"]
    assert result["unknown_partial_jobs_counted_at_registered_maximum"]==["blocked"]
    assert result["partial_jobs_require_explicit_recovery"]==["prefix"]
    with pytest.raises(ValueError):prospective_remaining([rows[0],rows[0]])


def test_zero_call_checkpoint_recovery_is_not_phase_ready():
    rows=[dict(id="recover",native_calls=10,remaining_native_calls=0,status="FINAL_CHECKPOINT_RECOVERY_REQUIRED")]
    result=prospective_remaining(rows)
    assert result["remaining_calls_upper_bound_if_original_inventory_audits"]==0
    assert result["partial_jobs_require_explicit_recovery"]==["recover"]
    assert not result["phase_authorization_available_from_inventory"]
