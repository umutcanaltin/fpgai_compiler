"""Pure source-receipt regression fixtures, not native evidence."""
from copy import deepcopy
import pytest
from rl_environment.evaluation.hardware_preflight_receipt import validate_preflight,VARIANTS,SOURCE_POOL_SIZE,source_pool_seed


def fixture():
    def h(i):return f"{i:064x}"
    term=dict(termination="policy_stop",accepted_architecture_edits=0,accepted_stop_actions=1,recorded_source_draws=1,max_architecture_edits=4,native_calls_before_termination=0)
    plan={"task_definitions":[dict(id="a",onnx_sha256=h(7),samples_sha256=h(8))],
          "jobs":[{"plan":dict(original_vitis_calls_per_episode=2,seed=1,method="ppo",message_passing=True,trial_history=True,contract_features=True)}],
          "registered_warm_start":{"enabled":True}}
    row=dict(task_id="a",onnx_sha256=h(7),samples_sha256=h(8),native_vitis_calls=0,initial_host_float_check={"accepted":True},
        initial_state_sha256=h(0),preview_state_sha256=h(1),
        source_packages=[dict(state_sha256=h(i),cpp_sha256=h(4),testbench_sha256=h(5),tcl_sha256=h(6),evidence="E1-source-ready-for-vitis",native_vitis_calls=0) for i in range(3)],
        source_only_novel_walk=dict(steps=2,states=[{"state_sha256":h(1)},{"state_sha256":h(2)}],initial_state_sha256=h(0),native_vitis_calls=0,policy_updates=0),
        source_only_warm_start=dict(max_source_edits=4,representative_seed=1,native_vitis_calls=0,policy_updates=0,source_pool_preflight_size=SOURCE_POOL_SIZE,source_pool_seed=source_pool_seed(1,"a"),source_pool_state_sha256=[h(1),h(2)]*4,
            macro_representation_variants=[dict(variant=v,initial_policy_sha256=h(3),greedy_state_sha256=h(0),sampled_state_sha256=h(1),greedy_termination=dict(term),sampled_termination=dict(term),native_vitis_calls=0,policy_updates=0) for v in VARIANTS]))
    return {"status":"SOURCE_PREFLIGHT_PASSED_NOT_NATIVE_QUALIFIED","native_vitis_calls":0,"tasks":[row]},plan


def test_complete_warm_receipt_and_rejection():
    receipt,plan=fixture()
    assert validate_preflight(receipt,plan)["warm_tasks_checked"]==1
    for field in ("source_only_warm_start","source_packages","onnx_sha256"):
        broken=deepcopy(receipt);broken["tasks"][0].pop(field)
        with pytest.raises((KeyError,ValueError)):validate_preflight(broken,plan)
    for field,value in (("native_vitis_calls",1),("source_pool_state_sha256",["bad","bad"]),("representative_seed",2),("source_pool_seed",0),("source_pool_preflight_size",2)):
        broken=deepcopy(receipt);broken["tasks"][0]["source_only_warm_start"][field]=value
        with pytest.raises(ValueError):validate_preflight(broken,plan)


def test_variant_and_sampled_stop_integrity():
    receipt,plan=fixture()
    for field,value in (("initial_policy_sha256","f"*64),("sampled_state_sha256","f"*64),("policy_updates",1)):
        broken=deepcopy(receipt);broken["tasks"][0]["source_only_warm_start"]["macro_representation_variants"][0][field]=value
        with pytest.raises(ValueError):validate_preflight(broken,plan)
    broken=deepcopy(receipt);term=broken["tasks"][0]["source_only_warm_start"]["macro_representation_variants"][0]["sampled_termination"]
    term.update(termination="source_menu_exhausted",accepted_stop_actions=0)
    with pytest.raises(ValueError):validate_preflight(broken,plan)


def test_fixed_receipt_and_duplicate_task():
    receipt,plan=fixture()
    plan["registered_warm_start"]["enabled"]=False
    with pytest.raises(ValueError):validate_preflight(receipt,plan)
    receipt["tasks"][0]["source_only_warm_start"]=None
    assert validate_preflight(receipt,plan)["warm_tasks_checked"]==0
    receipt["tasks"].append(deepcopy(receipt["tasks"][0]))
    with pytest.raises(ValueError):validate_preflight(receipt,plan)
