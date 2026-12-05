"""CPU fixture analysis only: never native performance evidence."""
import pytest
from rl_environment.evaluation.hardware_capacity import smoke_projection
from rl_environment.experiments.hardware_publication import primary_curves


def test_capacity_is_smoke_based_and_not_guaranteed():
    out=smoke_projection([100,300],[5.,15.],10,free_bytes=1024**3+4500)
    assert out["projected_case_bytes_at_smoke_mean"]==2000
    assert out["projected_serial_vendor_seconds_at_smoke_mean"]==100
    assert out["conservative_smoke_based_free_bytes_floor"]==1024**3+4500
    assert out["floor_fits_current_free_storage"]
    with pytest.raises(ValueError):
        smoke_projection([1],[None],10,free_bytes=100)


def test_primary_curve_excludes_application_and_preserves_censoring():
    plan={"registered_analysis":{"primary_test_task_ids":["base"]},
          "options":{"seeds":[111]},
          "jobs":[{"plan":{"split":"test","original_vitis_calls_per_episode":2}}]}
    rows=[]
    for b in ("random","untrained_gnn"):
        for i in (1,2):
            rows.append({"split":"test","seed":"111","task_id":"base","budget":str(i),
                        "baseline":b,"candidate":"ppo","baseline_best_ns":"",
                        "candidate_best_ns":"" if i==1 else "12"})
            rows.append({**rows[-1],"task_id":"application","candidate_best_ns":"1"})
    out=primary_curves(plan,rows)
    assert len(out)==4 and out[0]["candidate_win_score"]==.5
    assert out[1]["candidate_win_score"]==1
    assert out[1]["conditional_geometric_candidate_over_baseline_ratio"] is None
    with pytest.raises(ValueError,match="Incomplete"):
        primary_curves(plan,rows[:-2])
