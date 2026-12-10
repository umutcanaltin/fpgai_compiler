"""Setup regression uses actual catalog/plan and stubbed source preflight only."""
import json
import pytest
pytest.importorskip("onnx")
from rl_environment.experiments import hardware_paper_setup as setup
from rl_environment.experiments import hardware_experiment as experiment


def fixture_preflight(tasks, **kw):
    from rl_environment.evaluation.hardware_preflight_receipt import VARIANTS,SOURCE_POOL_SIZE,source_pool_seed
    n=kw["calls_per_episode"]
    enabled=kw["clock_regime"]=="search" and kw["reward_mode"]=="dense_latency"
    seed=min(p["seed"] for p in kw["policy_plans"] if p["method"]=="ppo")
    def digest(i):return f"{i:064x}"
    term={"termination":"policy_stop","accepted_architecture_edits":0,"accepted_stop_actions":1,
          "recorded_source_draws":1,"max_architecture_edits":4,"native_calls_before_termination":0}
    warm={"representative_seed":seed,"max_source_edits":4,"native_vitis_calls":0,"policy_updates":0,
          "source_pool_preflight_size":SOURCE_POOL_SIZE,"source_pool_state_sha256":[digest(1),digest(2)]*4,
          "macro_representation_variants":[{"variant":v,"initial_policy_sha256":digest(5),
            "greedy_state_sha256":digest(0),"sampled_state_sha256":digest(1),
            "greedy_termination":term,"sampled_termination":term,"native_vitis_calls":0,"policy_updates":0} for v in VARIANTS]} if enabled else None
    return {"status":"SOURCE_PREFLIGHT_PASSED_NOT_NATIVE_QUALIFIED","native_vitis_calls":0,
            "fixture_only":True,"tasks":[{"task_id":t.id,"initial_state_sha256":digest(0),"preview_state_sha256":digest(1),
            "onnx_sha256":t.onnx_sha256,"samples_sha256":t.samples_sha256,"native_vitis_calls":0,"initial_host_float_check":{"accepted":True},
            "source_packages":[{"state_sha256":digest(i),"cpp_sha256":digest(4),"testbench_sha256":digest(5),
                "tcl_sha256":digest(6),"evidence":"E1-source-ready-for-vitis","native_vitis_calls":0} for i in range(3)],
            "source_only_warm_start":{**warm,"source_pool_seed":source_pool_seed(seed,t.id)} if warm else None,
            "source_only_novel_walk":{"steps":n,"initial_state_sha256":digest(0),
                "native_vitis_calls":0,"policy_updates":0,"states":[{"state_sha256":digest(i+1)} for i in range(n)]}} for t in tasks]}


def assert_manifest_cli_parses(execution,monkeypatch):
    """Use actual runner parsers, stopping before any experiment entry point."""
    import argparse
    import importlib
    from rl_environment.evaluation.hardware_execution_manifest import stage_argv
    class ParsedWithoutExecution(Exception):
        pass
    parse=argparse.ArgumentParser.parse_args
    captured=[]
    def intercept(parser,args=None,namespace=None):
        value=parse(parser,args,namespace)
        captured.append(value)
        raise ParsedWithoutExecution()
    with monkeypatch.context() as no_execution:
        no_execution.setattr(argparse.ArgumentParser,"parse_args",intercept)
        for stage in execution["stages"]:
            mode=stage["mode"]
            if mode=="unavailable":continue
            budget=stage["max_hls_calls"]+stage["max_vivado_calls"]
            if mode=="case":
                ids=stage.get("registered_case_ids") or ["fixture_original_case"]
                if budget==0:continue
                command=stage_argv(stage,authorize=1,case=ids[0])
            elif mode=="phase":command=stage_argv(stage,authorize=budget)
            else:command=stage_argv(stage)
            module=importlib.import_module(command[1])
            before=len(captured)
            with pytest.raises(ParsedWithoutExecution):
                module.main(command[2:])
            assert len(captured)==before+1,stage["id"]


def test_setup_prepares_matched_regimes_without_native(tmp_path, monkeypatch):
    monkeypatch.setattr(setup,"_source_revision",lambda:"a"*40)
    monkeypatch.setattr(experiment,"_source_revision",lambda:"a"*40)
    monkeypatch.setattr(setup,"_runtime_identity",lambda:{"fixture":True})
    monkeypatch.setattr(setup.shutil,"which",lambda _: "/fixture/g++")
    monkeypatch.setattr(setup,"source_preflight",fixture_preflight)
    monkeypatch.setattr(experiment,"run_campaign",lambda **kw:pytest.fail("native forbidden"))
    result=setup.setup(tmp_path/"study",seeds=[111,222,333])
    assert result["native_calls_by_setup"]==0 and not result["native_training_started"]
    assert len(result["registrations"])==2
    plans=[json.loads(open(s["full_plan"]).read()) for s in result["registrations"]]
    assert plans[0]["task_definitions"]==plans[1]["task_definitions"]
    assert plans[0]["options"]["clock_regime"]=="fixed"
    assert plans[1]["options"]["clock_regime"]=="search"
    assert all(s["smoke_calls"]==160 and s["full_calls"]==36600 for s in result["registrations"])
    assert not (tmp_path/"study"/"fixed"/"full_native").exists()
    assert (tmp_path/"study"/"setup.json").is_file()
    status=setup.readiness(tmp_path/"study")
    assert status["status"]=="SOURCE_SETUP_REVALIDATED"
    assert all(not x["smoke_accepted"] for x in status["studies"])
    assert status["native_inventory_checked"] is True
    with monkeypatch.context() as no_inventory:
        no_inventory.setattr(setup,"experiment_status",lambda *_:pytest.fail("Unexpected inventory scan"))
        no_inventory.setattr(setup,"verify_smoke_acceptance",lambda *_:pytest.fail("Unexpected native replay"))
        from rl_environment.experiments.hardware_execution_manifest import manifest as source_manifest
        source=setup.readiness(tmp_path/"study",include_native_inventory=False)
        assert source["native_inventory_checked"] is False
        assert all(x["smoke_accepted"] is None for x in source["studies"])
        assert source_manifest(tmp_path/"study")["source_registration_verified"]
    from rl_environment.experiments.hardware_execution_manifest import manifest
    execution=manifest(tmp_path/"study")
    assert execution["maximum_registered_hls_calls"]==result["protocol_coverage"]["maximum_registered_hls_calls"]
    assert execution["maximum_registered_vivado_calls"]==result["protocol_coverage"]["separate_max_vivado_calls"]
    assert result["protocol_coverage"]["family_transfer_registered"]
    assert plans[1]["registered_family_transfer"]["graphs_per_source_family"]==50
    assert plans[1]["registered_family_transfer"]["max_native_calls"]==4200
    assert not execution["native_launches_authorized"]
    assert_manifest_cli_parses(execution,monkeypatch)
    from rl_environment.evaluation.hardware_paper_campaign import campaign_schedule,paper_questions
    campaign=campaign_schedule(execution)
    assert sum(b["hls"] for b in campaign["block_maxima"].values())==execution["maximum_registered_hls_calls"]
    assert sum(b["vivado"] for b in campaign["block_maxima"].values())==execution["maximum_registered_vivado_calls"]
    assert len(paper_questions(campaign,result["protocol_coverage"]))==8
    with pytest.raises(FileExistsError):
        setup.setup(tmp_path/"study",seeds=[111,222,333])


def test_setup_refuses_partial_application_intake(tmp_path):
    with pytest.raises(ValueError,match="both original"):
        setup.setup(tmp_path/"study",mlp_directory="only_mlp")
    assert not (tmp_path/"study").exists()


def test_frequency_setup_reuses_exact_original_cohort_and_budget(tmp_path,monkeypatch):
    from rl_environment.experiments import hardware_frequency as frequency
    monkeypatch.setattr(setup,"_source_revision",lambda:"a"*40)
    monkeypatch.setattr(experiment,"_source_revision",lambda:"a"*40)
    monkeypatch.setattr(setup,"_runtime_identity",lambda:{"fixture":True})
    monkeypatch.setattr(setup.shutil,"which",lambda _: "/fixture/g++")
    monkeypatch.setattr(setup,"source_preflight",fixture_preflight)
    monkeypatch.setattr(frequency,"source_preflight",fixture_preflight)
    monkeypatch.setattr(experiment,"run_campaign",lambda **kw:pytest.fail("native forbidden"))
    result=setup.setup(tmp_path/"study",seeds=[111,222,333],frequency=True)
    saved,source,plans=frequency.load(tmp_path/"study"/"search"/"frequency")
    assert plans["full"]["task_definitions"]==source["task_definitions"]
    assert plans["full"]["options"]["reward_mode"]=="dense_frequency"
    assert saved["frequency_full_calls"]==source["total_native_call_budget"]
    assert result["protocol_coverage"]["frequency_study_registered"]
    assert not (tmp_path/"study"/"search"/"frequency"/"full_native").exists()
    assert setup.readiness(tmp_path/"study")["protocol_coverage"]["frequency_study_registered"]
    from rl_environment.experiments.hardware_execution_manifest import manifest
    execution=manifest(tmp_path/"study")
    assert execution["maximum_registered_hls_calls"]==result["protocol_coverage"]["maximum_registered_hls_calls"]
    assert execution["maximum_registered_vivado_calls"]==result["protocol_coverage"]["separate_max_vivado_calls"]
    assert "search.frequency.report" in {r["id"] for r in execution["stages"]}
    assert_manifest_cli_parses(execution,monkeypatch)
