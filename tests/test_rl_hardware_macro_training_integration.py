"""Real compiler/Gym/PPO with a deliberately fake vendor boundary; no QoR evidence."""
from pathlib import Path
import json
import pytest
pytest.importorskip("onnx")
pytest.importorskip("gymnasium")
torch=pytest.importorskip("torch")

from examples.make_hw_rl_scenario_demo import make_demo_catalog
from rl_environment.experiments import hardware_campaign as campaign
from rl_environment.experiments import hardware_macro_training as macro
from rl_environment.infrastructure import hardware_native
from rl_environment.environments.hardware_space import RESOURCE_NAMES


def test_macro_train_resume_and_readonly_exact_replay(tmp_path,monkeypatch):
    manifest=make_demo_catalog(tmp_path/"catalog",clock_ns=32.)
    tasks=tuple(t for t in campaign.read_tasks(manifest) if t.id=="train_dense_mlp")
    assert len(tasks)==1
    task=tasks[0]
    attempted=[]
    identity={"executable":"/CPU_FIXTURE","version_output":"NOT VITIS"}
    def fixture_audit(case,state,samples):
        case=Path(case)
        assert (case/"CPU_FIXTURE_NOT_NATIVE").is_file()
        plan=hardware_native.planned_case(state,samples)
        cycles=50+int(state.state_sha256[:4],16)%40
        return {"schema":hardware_native.AUDIT_SCHEMA,"state_sha256":state.state_sha256,
            "functional_sha256":state.functional_sha256,"source_cpp_sha256":plan["cpp_sha256"],
            "sample_sha256":plan["sample_sha256"],"case":str(case.absolute()),
            "requested_clock_ns":state.clock_ns,"native_calls_by_audit":0,"native_invocation_present":True,
            "reward":None,"qualified":True,"gate_failures":[],"board_qualified":False,
            "original_vitis_completed_successfully":True,"csim_passed":True,"csim_max_absolute_error":0.,
            "hls_worst_case_cycles":cycles,"raw_hls_worst_case_cycles":cycles,
            "hls_estimated_latency_ns":cycles*state.clock_ns,
            "hls_timing":{"hls_timing_feasible":True,"hls_estimated_clock_ns":state.clock_ns},
            "evidence":"E3-HLS-synthesis-report",
            "original_hls_resource_consumed":dict(zip(RESOURCE_NAMES,(10,10,1,1,0)))}
    def fixture_execute(case,state,samples,**kwargs):
        case=Path(case);case.mkdir()
        (case/"CPU_FIXTURE_NOT_NATIVE").write_text("not vendor evidence")
        attempted.append(case)
        return fixture_audit(case,state,samples)
    monkeypatch.setattr(macro,"execute_native_case",fixture_execute)
    monkeypatch.setattr(macro,"audit_native_case",fixture_audit)
    monkeypatch.setattr(hardware_native,"audit_native_case",fixture_audit)
    monkeypatch.setattr(macro,"_case_tool_identity",lambda _:identity)
    monkeypatch.setattr(macro,"_check_full_launch",lambda *a,**kw:None)
    saved={"source_revision_sha":"a"*40,"options":{"reward_mode":"dense_latency",
            "reward_reference_ns":10000.,"vitis":"CPU_FIXTURE","timeout":1}}
    source_job={"plan":{"hidden":16,"ppo_epochs":2,"ppo_clip":.2,"message_passing":True,
        "trial_history":True,"contract_features":True,"reward_mode":"dense_latency",
        "reward_reference_ns":10000.,"network_regime":"same"}}
    job={"id":"s111_macro_train","seed":111,"schedule":[task.id,task.id],"native_calls":2}
    args=(saved,tasks,job,source_job)
    acceptance={"tool_identity":identity}
    threads=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        continuous=macro.train(*args,tmp_path/"continuous",acceptance,2)
        partial=macro.train(*args,tmp_path/"segmented",acceptance,1,segment=1)
        assert partial["remaining"]==1
        with pytest.raises(ValueError,match="Authorized macro calls"):
            macro.train(*args,tmp_path/"segmented",acceptance,2,resume=True)
        resumed=macro.train(*args,tmp_path/"segmented",acceptance,1,resume=True)
        assert continuous["policy_sha256"]==resumed["policy_sha256"]
        assert len(attempted)==len(set(attempted))==4
        corpus=[]
        audit=macro.audit(*args,tmp_path/"segmented",acceptance,collector=corpus)
        assert audit==resumed and len(attempted)==4 and len(corpus)==2
        from rl_environment.evaluation.hardware_qor_surrogate import fit,score,model_digest
        from rl_environment.evaluation.hardware_warm_start import random_source_pool
        predictor,receipt=fit(corpus,seed=111,reference_ns=10000.)
        heldout=next(t for t in campaign.read_tasks(manifest) if t.split=="validation")
        env=campaign._environment(heldout,root=tmp_path/"heldout_source",calls_per_episode=2,native=False,
            vitis="CPU_FIXTURE",timeout=1,clock_regime="search",reward_mode="dense_latency",reward_reference_ns=10000.)
        try:
            env.reset(seed=111);pool=random_source_pool(env,edits=4,seed=23,pool_size=2)
            env.reset(seed=111);repeated=random_source_pool(env,edits=4,seed=23,pool_size=2)
            assert [v[0].state_sha256 for v in pool]==[v[0].state_sha256 for v in repeated]
            assert [v[1] for v in pool]==[v[1] for v in repeated]
            assert [score(predictor,v[2],10000.) for v in pool]==[score(predictor,v[2],10000.) for v in repeated]
            assert model_digest(predictor)==receipt["weights_sha256"]
            assert env.calls==0 and not env.history and len(attempted)==4
        finally:env.close()
        record=tmp_path/"segmented"/job["id"]/"episode_000001"/"trial.json"
        value=json.loads(record.read_text());value["reward"]=999.
        record.write_text(json.dumps(value))
        rejected=[]
        with pytest.raises(ValueError,match="gradient/receipt"):
            macro.audit(*args,tmp_path/"segmented",acceptance,collector=rejected)
        assert not rejected and len(attempted)==4
    finally:
        torch.set_num_threads(threads)
