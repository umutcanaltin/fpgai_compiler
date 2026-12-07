"""Manifest fixture: no source compiler or native tools."""
import pytest
from rl_environment.evaluation.hardware_execution_manifest import build_execution_manifest,stage_argv


def plan(*,full,extras=False):
    return {"total_native_call_budget":30,"native_calls_by_split":{"train":10,"validation":10,"test":10},
        "registered_followup":{"reference_task_ids":["a"] if full else [],"physical_max_vivado_calls":3 if full else 0},
        "registered_warm_start":{"enabled":extras,"macro_training_native_calls":2,"evaluation_native_calls":4},
        "registered_family_transfer":{"enabled":extras,"training_native_calls":3,"evaluation_native_calls":5},
        "registered_hybrid_physical":{"max_vivado_calls":7 if extras else 0}}


def test_complete_dag_reconciles_every_tool_budget():
    setup={"registrations":[{"clock_regime":"fixed","supplemental_studies":{"external_hls4ml":{}}},
                           {"clock_regime":"search","supplemental_studies":{"frequency":{},"device_transfer":{}}}],
        "protocol_coverage":{"maximum_registered_hls_calls":180+3+12+16+11+2,"separate_max_vivado_calls":9+14}}
    plans={"fixed":{"smoke":plan(full=False),"full":plan(full=True)},
           "search":{"smoke":plan(full=False,extras=True),"full":plan(full=True,extras=True),
                     "frequency_smoke":plan(full=False),"frequency_full":plan(full=True)}}
    transfers={"search":{"target_smoke_calls":7,"jobs":[{"id":"job","plan":{"planned_max_original_vitis_calls":4}}]}}
    externals={"fixed":{"cases":[{"case_id":"a","prepared":True},{"case_id":"b","prepared":False,"status":"UNAVAILABLE"}]}}
    result=build_execution_manifest("/fixture",setup,plans,transfers=transfers,externals=externals)
    stages={s["id"]:s for s in result["stages"]}
    assert result["maximum_registered_hls_calls"]==224
    assert result["maximum_registered_vivado_calls"]==23
    assert result["unavailable_source_stages"]==["fixed.external.b"]
    assert stages["search.family.report"]["requires"]==["search.family.full.evaluate","search.warm.full.evaluate"]
    assert stages["search.hybrid_physical.full.prepare"]["requires"]==["search.warm.full.evaluate","search.hybrid_physical.smoke.audit"]
    assert stage_argv(stages["search.train"],authorize=10)[-1]=="10"
    assert stage_argv(stages["fixed.followup.reference"],authorize=1,case="a")[-3:]==["a","--authorize-calls","1"]
    for row,kw in ((stages["search.train"],{"authorize":11}),(stages["fixed.external.b"],{"authorize":1}),
                   (stages["fixed.followup.reference"],{"authorize":1,"case":"x"}),(stages["clock_comparison"],{"authorize":0})):
        with pytest.raises(ValueError):stage_argv(row,**kw)
    with pytest.raises(ValueError,match="reconcile"):
        build_execution_manifest("/fixture",{**setup,"protocol_coverage":{**setup["protocol_coverage"],"maximum_registered_hls_calls":223}},plans,transfers=transfers,externals=externals)
