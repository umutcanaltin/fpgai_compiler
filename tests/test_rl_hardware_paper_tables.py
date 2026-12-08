"""Paper table fixtures: preserve qualified, failed and unavailable rows."""
import pytest
from rl_environment.evaluation.hardware_paper_tables import physical_rows,evidence_rows,stage_budget_rows,csv_new

def test_physical_flat_table_retains_missing_without_imputation(tmp_path):
    base={"task_id":"g","method":"ppo","part":"part"}
    original={"physical_cases":[{**base,"id":"a","prepared":True,"clock_ns":10.},
                                {**base,"id":"b","prepared":False}]}
    observation={"physical":[{"id":"a","strict_clean_DRC_E4":True,"status":"STRICT_CLEAN_DRC_OOC_E4",
        "requested_clock_ns":10.,"validated_routed_requested_frequency_mhz":100.,
        "physical_report":{"utilization":{"lut":42},"drc":{"violations":0}},
        "internal_timing":{"metrics":{"setup":{"worst_slack_ns":.2}}}},
        {"id":"b","strict_clean_DRC_E4":False,"status":"NO_QUALIFIED_HLS_CASE_NO_REPLACEMENT"}],
        "routed_clock_sweep":[{"task_id":"g","method":"ppo"}]}
    rows,sweeps,refs=physical_rows("search.hybrid_physical.full.audit",observation,original)
    assert rows[0]["lut"]==42 and rows[0]["setup_worst_slack_ns"]==.2
    assert rows[1]["lut"] is None and rows[1]["validated_routed_requested_frequency_mhz"] is None
    assert not rows[0]["board_latency_measured"] and not rows[0]["global_max_frequency_proven"]
    assert len(sweeps)==1 and not refs
    csv_new(tmp_path/"table.csv",rows)
    assert "NO_QUALIFIED_HLS_CASE_NO_REPLACEMENT" in (tmp_path/"table.csv").read_text()
    with pytest.raises(ValueError):physical_rows("stage",{**observation,"physical":observation["physical"][:1]},original)

def test_evidence_and_budget_are_distinct():
    q={"id":"RQ1","question":"q","status":"RESULTS_AVAILABLE_WITH_LIMITATIONS","interpretation_limit":"limit","result_stages":["a"]}
    a={"a":{"stage_result":"stages/a/result.json","original_report_artifacts":{"foo.csv":"hash"},"limitations":["missing"]}}
    assert [r["file"] for r in evidence_rows([q],a)]==["stages/a/result.json","reports/foo.csv"]
    schedule={"stages":[dict(id="a",block="full",mode="case",max_hls_calls=0,max_vivado_calls=3)]}
    result=stage_budget_rows(schedule,{"a":{"authorized_hls_calls":0,"authorized_vivado_calls":1,"limitations":[]}})
    assert result[0]["registered_vivado_max"]==3 and result[0]["original_vivado_authorization"]==1
    assert result[0]["authorization_is_not_actual_measured_calls"]
