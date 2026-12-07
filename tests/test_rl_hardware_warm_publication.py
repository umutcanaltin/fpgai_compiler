"""CPU report fixtures only; never measured hardware results."""
from rl_environment.evaluation.hardware_warm_publication import architecture_row,write_figures
import pytest


def test_architecture_summary_retains_missing_feasible_result():
    job={"seed":1,"arm":"cold_search","calls_per_task":1}
    initial={"suggested_state_sha256":"a","source_edits":[],"suggested_requests":[]}
    rows=[{"state_sha256":"a","step":0,"proposal":None,"qualified":False,"qualified_latency_ns":None,"requested_clock_ns":10.}]
    row=architecture_row(job,"x",initial,rows,vendor_seconds=3.)
    assert row["best_latency_ns"] is None and row["best_requested_mhz"] is None
    assert row["native_calls"]==1 and row["qualified_calls"]==0 and row["recorded_vendor_seconds"]==3.
    with pytest.raises(ValueError):architecture_row(job,"x",{**initial,"suggested_state_sha256":"b"},rows,vendor_seconds=3.)


def test_publication_figures_require_complete_primary_curves(tmp_path):
    pytest.importorskip("matplotlib")
    a,b="cold_search","macro_trained_init_search"
    equal=[dict(baseline=a,candidate=b,budget=i,candidate_win_score=.5,candidate_feasible_fraction=.5,baseline_feasible_fraction=.5) for i in (1,2)]
    ext=[dict(baseline=a,candidate=b,target_factor=f,candidate_reach_fraction_all_registered=.5,reference_budget=6,candidate_budget=2) for f in (1.,1.05,1.1)]
    paths=write_figures(tmp_path,equal,ext,primary_contrasts=[[a,b]],split="test")
    assert len(paths)==6 and all((tmp_path/p).stat().st_size>0 for p in paths)
    with pytest.raises(ValueError,match="Incomplete"):write_figures(tmp_path,equal[1:],ext,primary_contrasts=[[a,b]],split="test")
    with pytest.raises(FileExistsError):write_figures(tmp_path,equal,ext,primary_contrasts=[[a,b]],split="test")
