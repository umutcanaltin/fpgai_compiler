"""Paper-wide schedule/claim coverage tests; no native execution."""
import pytest
from rl_environment.evaluation.hardware_paper_campaign import campaign_schedule,admit_block,check_stage_result,paper_questions

def fixture():
    def row(id,requires=(),h=0,v=0,mode="phase"):
        return dict(id=id,requires=list(requires),max_hls_calls=h,max_vivado_calls=v,mode=mode)
    stages=[row("fixed.smoke",h=5),row("fixed.train",["fixed.smoke"],h=100),
            row("search.smoke",h=5),row("search.warm.smoke.train",["search.smoke"],h=2),
            row("search.hybrid_physical.smoke.audit",["search.warm.smoke.train"],v=0,mode="read_only"),
            row("search.hybrid_physical.capacity",["search.hybrid_physical.smoke.audit"],mode="read_only"),
            row("search.train",["search.smoke"],h=100),
            row("search.publication",["search.train"],mode="read_only")]
    return dict(stages=stages,maximum_registered_hls_calls=212,maximum_registered_vivado_calls=0)

def test_smoke_first_and_exact_block_authorization():
    doc=campaign_schedule(fixture())
    assert doc["block_maxima"]=={"smoke":{"hls":12,"vivado":0},"full":{"hls":200,"vivado":0}}
    assert [s["block"] for s in doc["stages"]]==["smoke"]*5+["full"]*3
    with pytest.raises(ValueError,match="smoke block"):admit_block(doc,"full",[],hls_max=200,vivado_max=0)
    done=[s["id"] for s in doc["stages"] if s["block"]=="smoke"]
    assert len(admit_block(doc,"full",done,hls_max=200,vivado_max=0))==3
    assert len(admit_block(doc,"smoke",["fixed.smoke"],hls_max=7,vivado_max=0))==4
    with pytest.raises(ValueError,match="upper-bound"):admit_block(doc,"smoke",[],hls_max=11,vivado_max=0)
    bad=fixture();bad["stages"][2]["requires"]=["fixed.train"]
    with pytest.raises(ValueError,match="depends on full"):campaign_schedule(bad)

def test_physical_negative_results_not_incomplete_evidence():
    s={"id":"search.hybrid_physical.full.audit","mode":"read_only"}
    row={"status":"ROUTED_OBSERVATION_NOT_STRICT_E4","strict_clean_DRC_E4":False}
    assert check_stage_result(s,{"physical":[row]})==["no_strict_qualified_physical_route"]
    with pytest.raises(ValueError):check_stage_result({**s,"id":"search.hybrid_physical.smoke.audit"},{"physical":[row]})
    with pytest.raises(ValueError):check_stage_result(s,{"physical":[{**row,"status":"NOT_AUDITED"}]})
    assert check_stage_result({"id":"fixed.external.report","mode":"read_only"},{"matched_full_budget_comparison_available":False,"external_attempt_coverage":{"all_prepared_attempts_audited":True,"audited_prepared_attempts":1,"prepared_slots":1,"failed_process_attempts":0}})
    questions=paper_questions(campaign_schedule(fixture()),{"trained_application_models_registered":False})
    assert questions[0]["registration_complete"] and not questions[6]["registration_complete"]


def test_next_stage_requires_exact_id_budget_and_prefix():
    from rl_environment.evaluation.hardware_paper_campaign import next_stage,admit_next
    doc=campaign_schedule(fixture())
    assert next_stage(doc,[])["id"]=="fixed.smoke"
    assert admit_next(doc,[],ident="fixed.smoke",hls_max=5,vivado_max=0)["id"]=="fixed.smoke"
    for ident,h,v in (("fixed.train",100,0),("fixed.smoke",True,0),("fixed.smoke",5,False),("fixed.smoke",4,0)):
        with pytest.raises(ValueError):admit_next(doc,[],ident=ident,hls_max=h,vivado_max=v)
    with pytest.raises(ValueError,match="prefix"):next_stage(doc,["search.smoke"])
    done=[s["id"] for s in doc["stages"]]
    assert next_stage(doc,done) is None


def test_physical_failed_attempt_is_not_external_failure_or_qualified_route():
    from rl_environment.evaluation.hardware_physical_outcomes import FAILED_ATTEMPT
    from rl_environment.evaluation.hardware_external_outcomes import FAILED_ATTEMPT as EXTERNAL_FAILED
    stage={"id":"search.followup.audit","mode":"read_only"}
    row={"status":FAILED_ATTEMPT,"strict_clean_DRC_E4":False}
    assert check_stage_result(stage,{"physical":[row]})==[
        "some_audited_vivado_attempts_failed_no_E4_not_design_infeasibility",
        "no_strict_qualified_physical_route"]
    with pytest.raises(ValueError,match="incomplete or unaudited"):
        check_stage_result(stage,{"physical":[{**row,"status":EXTERNAL_FAILED}]})
