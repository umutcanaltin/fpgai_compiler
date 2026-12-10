"""End-to-end orchestration fixtures with simulated CLI output, no vendor tools."""
import json
from types import SimpleNamespace
import pytest
from rl_environment.experiments import hardware_paper_campaign as paper
from rl_environment.evaluation.hardware_paper_campaign import campaign_schedule
from rl_environment.evaluation.hardware_execution_manifest import CALLS


def setup_fixture(monkeypatch,tmp_path):
    def stage(id,requires,hls,flag):
        return {"id":id,"requires":requires,"mode":"phase","max_hls_calls":hls,"max_vivado_calls":0,
                "argv":["-m","fixture",flag,"--authorize-calls",CALLS]}
    stages=[stage("search.smoke",[],2,"--run-smoke"),stage("search.train",["search.smoke"],3,"--run-phase")]
    schedule=campaign_schedule({"stages":stages,"maximum_registered_hls_calls":5,"maximum_registered_vivado_calls":0})
    schedule.update(setup_sha256="fixture",source_revision_sha="fixture",research_questions=[],source_coverage_blockers=[])
    monkeypatch.setattr(paper,"_plan",lambda root:(tmp_path,schedule))
    monkeypatch.setattr(paper,"_launch_tools",lambda *a:[])
    monkeypatch.setattr(paper,"_capacity",lambda *a:{"known_floor_fits_current_free_storage":True,"complete_capacity_estimate":True})
    (tmp_path/"setup.json").write_text(json.dumps({"comprehensive_requested":True}))
    calls=[]
    def invoke(argv,stdout,stderr,check):
        calls.append(argv)
        stdout.write('{"completed_episode":1}\n')
        stdout.write(json.dumps({"status":"AUDITED_SMOKE_ACCEPTED" if "--run-smoke" in argv else "AUDITED_PHASE_COMPLETE"},indent=2)+"\n")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(paper.subprocess,"run",invoke)
    return schedule,calls


def test_block_journal_and_complete_collection(tmp_path,monkeypatch):
    schedule,calls=setup_fixture(monkeypatch,tmp_path)
    with pytest.raises(ValueError):paper.run_block(tmp_path,"full",hls_max=3,vivado_max=0)
    smoke=paper.run_block(tmp_path,"smoke",hls_max=2,vivado_max=0)
    assert smoke["hls_calls_authorized_this_block"]==2
    assert len(calls)==1 and paper.status(tmp_path)["remaining_block_maxima"]["smoke"]["hls"]==0
    paper.run_block(tmp_path,"smoke",hls_max=0,vivado_max=0)
    assert len(calls)==1
    paper.run_block(tmp_path,"full",hls_max=3,vivado_max=0)
    assert len(calls)==2
    out=tmp_path/"bundle";summary=paper.collect(tmp_path,out)
    assert summary["authorized_hls_calls"]==5 and not summary["raw_native_evidence_reaudited_by_collection"]
    assert (out/"paper_results_manifest.json").is_file()
    (tmp_path/"paper_campaign_journal"/"search.smoke"/"stdout.log").write_text("tamper")
    with pytest.raises(ValueError,match="journal changed"):paper.status(tmp_path)


def test_failed_stage_requires_explicit_zero_call_reconciliation(tmp_path,monkeypatch):
    schedule,calls=setup_fixture(monkeypatch,tmp_path)
    original=paper.subprocess.run
    monkeypatch.setattr(paper.subprocess,"run",lambda *a,**kw:SimpleNamespace(returncode=2))
    with pytest.raises(RuntimeError,match="stage failed"):paper.run_block(tmp_path,"smoke",hls_max=2,vivado_max=0)
    assert paper.status(tmp_path)["blocked_attempted_stages"]==["search.smoke"]
    with pytest.raises(ValueError,match="no automatic retry"):paper.run_block(tmp_path,"smoke",hls_max=2,vivado_max=0)
    with pytest.raises(RuntimeError,match="stage failed"):paper.reconcile_stage(tmp_path,"search.smoke")
    monkeypatch.setattr(paper.subprocess,"run",original)
    result=paper.reconcile_stage(tmp_path,"search.smoke")
    assert result["status"]=="STAGE_RECONCILED_WITH_ZERO_NATIVE_CALLS" and calls[0][-1]=="0"
    assert paper.status(tmp_path)["completed_stage_ids"]==["search.smoke"]
    assert (tmp_path/"paper_campaign_journal"/"search.smoke"/"stdout.log").read_text()==""
    assert (tmp_path/"paper_campaign_journal"/"search.smoke"/"recovery_000000"/"stderr.log").is_file()
    assert (tmp_path/"paper_campaign_journal"/"search.smoke"/"recovery_000001"/"result.json").is_file()


def test_all_paper_prevalidates_both_budgets_and_runs_verified_collection(tmp_path,monkeypatch):
    _,calls=setup_fixture(monkeypatch,tmp_path)
    out=tmp_path/"bundle"
    with pytest.raises(ValueError,match="whole-paper"):paper.run_all(tmp_path,out,hls_max=4,vivado_max=0)
    assert not calls
    def collect(root,output,*,verified):
        assert verified and len(calls)==2
        output.mkdir();(output/"paper_results_manifest.json").write_text("{}")
        return {"receipt_backed_native_accounting":{"fixture":True}}
    monkeypatch.setattr(paper,"_collect",collect)
    result=paper.run_all(tmp_path,out,hls_max=5,vivado_max=0)
    assert result["status"]=="PAPER_CAMPAIGN_COMPLETED_VERIFIED_BUNDLE"
    assert [r[-1] for r in calls]==["2","3"]
    assert result["receipt_backed_native_accounting"]=={"fixture":True}


def test_all_paper_does_not_bypass_capacity_gate(tmp_path,monkeypatch):
    _,calls=setup_fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(paper,"_capacity",lambda *a:{"known_floor_fits_current_free_storage":False})
    out=tmp_path/"bundle"
    with pytest.raises(ValueError,match="Insufficient combined"):paper.run_all(tmp_path,out,hls_max=5,vivado_max=0)
    assert len(calls)==1 and not out.exists()
    assert paper.status(tmp_path)["remaining_block_maxima"]["full"]["hls"]==3


def test_rewritten_authorization_rejected_even_with_matching_journal_hashes(tmp_path,monkeypatch):
    _,calls=setup_fixture(monkeypatch,tmp_path)
    paper.run_block(tmp_path,"smoke",hls_max=2,vivado_max=0)
    item=tmp_path/"paper_campaign_journal"/"search.smoke"
    attempt=json.loads((item/"attempt.json").read_text())
    receipt=json.loads((item/"completed.json").read_text())
    attempt["authorized_hls_calls"]=1
    attempt["argv"][-1]="1"
    (item/"attempt.json").write_text(json.dumps(attempt))
    receipt.update(attempt)
    receipt["journal_files_sha256"]=paper._journal_files(item)
    (item/"completed.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match="registered command or budget"):
        paper.status(tmp_path)
    assert len(calls)==1


def test_reconciliation_checks_original_command_before_any_execution(tmp_path,monkeypatch):
    _,calls=setup_fixture(monkeypatch,tmp_path)
    original=paper.subprocess.run
    monkeypatch.setattr(paper.subprocess,"run",lambda *a,**kw:SimpleNamespace(returncode=2))
    with pytest.raises(RuntimeError):paper.run_block(tmp_path,"smoke",hls_max=2,vivado_max=0)
    attempt=tmp_path/"paper_campaign_journal"/"search.smoke"/"attempt.json"
    changed=json.loads(attempt.read_text());changed["argv"][-1]="1"
    attempt.write_text(json.dumps(changed))
    monkeypatch.setattr(paper.subprocess,"run",original)
    with pytest.raises(ValueError,match="attempt provenance"):
        paper.reconcile_stage(tmp_path,"search.smoke")
    assert not calls


def test_next_is_journaled_and_interoperable_with_block(tmp_path,monkeypatch):
    _,calls=setup_fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(paper,"_launch_tools",lambda *a:[])
    assert paper.launch_info(tmp_path)["next_stage"]["id"]=="search.smoke"
    with pytest.raises(ValueError):paper.run_next(tmp_path,"search.train",hls_max=3,vivado_max=0)
    assert not calls and not (tmp_path/"paper_campaign_journal").exists()
    first=paper.run_next(tmp_path,"search.smoke",hls_max=2,vivado_max=0)
    assert first["next_stage"]["id"]=="search.train" and len(calls)==1
    monkeypatch.setattr(paper,"_capacity",lambda *a:{"known_floor_fits_current_free_storage":False})
    with pytest.raises(ValueError,match="Insufficient combined"):paper.run_next(tmp_path,"search.train",hls_max=3,vivado_max=0)
    assert len(calls)==1 and paper.launch_info(tmp_path)["next_stage"]["id"]=="search.train"
    monkeypatch.setattr(paper,"_capacity",lambda *a:{"known_floor_fits_current_free_storage":True,"complete_capacity_estimate":True})
    paper.run_block(tmp_path,"full",hls_max=3,vivado_max=0)
    assert len(calls)==2 and paper.launch_info(tmp_path)["status"]=="ALL_STAGES_JOURNALED"


def test_missing_tool_blocks_before_original_journal_allocation(tmp_path,monkeypatch):
    _,calls=setup_fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(paper,"_launch_tools",lambda *a:[{"registered_executable":"missing_vitis",
        "resolved_executable":None,"required_by_stages":["search.smoke"]}])
    with pytest.raises(ValueError,match="before original stage allocation"):
        paper.run_next(tmp_path,"search.smoke",hls_max=2,vivado_max=0)
    assert not calls and not (tmp_path/"paper_campaign_journal").exists()


def test_launch_tools_resolve_original_plan_without_vendor_call(tmp_path,monkeypatch):
    plan=tmp_path/"plan.json";plan.write_text(json.dumps({"options":{"vitis":"my_vitis"}}))
    base=tmp_path/"external";base.mkdir()
    (base/"external.json").write_text(json.dumps({"source_plan":str(plan)}))
    schedule={"stages":[
        {"id":"fixed.smoke","mode":"phase","max_hls_calls":2,"max_vivado_calls":0,"argv":["--plan-file",str(plan)]},
        {"id":"fixed.external.a","mode":"phase","max_hls_calls":1,"max_vivado_calls":0,"argv":["--root",str(base)]},
        {"id":"fixed.external.b","mode":"unavailable","max_hls_calls":1,"max_vivado_calls":0,"argv":None},
        {"id":"fixed.followup.physical","mode":"case","max_hls_calls":0,"max_vivado_calls":2,"argv":[]}]}
    monkeypatch.setattr(paper.shutil,"which",lambda name: "/tools/"+name if name=="my_vitis" else None)
    rows=paper._launch_tools(tmp_path,schedule,{})
    by_tool={r["tool"]:r for r in rows}
    assert by_tool["vitis_hls"]["required_by_stages"]==["fixed.smoke","fixed.external.a"]
    assert by_tool["vivado"]["resolved_executable"] is None


def test_all_checks_future_tool_paths_before_any_native_work(tmp_path,monkeypatch):
    _,calls=setup_fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(paper,"_launch_tools",lambda *a:[{"registered_executable":"missing_tool",
        "resolved_executable":None,"required_by_stages":["search.train"]}])
    with pytest.raises(ValueError,match="before original stage allocation"):
        paper.run_all(tmp_path,tmp_path/"bundle",hls_max=5,vivado_max=0)
    assert not calls and not (tmp_path/"paper_campaign_journal").exists()
    paper.run_block(tmp_path,"smoke",hls_max=2,vivado_max=0)
    assert len(calls)==1
    with pytest.raises(ValueError,match="before original stage allocation"):
        paper.run_block(tmp_path,"full",hls_max=3,vivado_max=0)
    assert len(calls)==1 and paper.status(tmp_path)["blocked_attempted_stages"]==[]
