"""Prospective balanced family-transfer fixtures; no native evidence."""
from types import SimpleNamespace
import pytest
from rl_environment.evaluation.hardware_family_transfer import family_transfer_contract,verify_family_job

def fixture():
    rows=[("d1","train","dense"),("d2","train","dense"),("c1","train","conv"),
          ("c2","train","conv"),("c3","train","conv"),("dt","test","dense"),("ct","test","conv"),("app","test","conv")]
    return [SimpleNamespace(id=i,split=s,trained_mnist_directory="/fixture" if i=="app" else None) for i,s,f in rows],{i:f for i,s,f in rows}

def test_balanced_training_and_directed_transfer():
    tasks,families=fixture()
    reg=family_transfer_contract(tasks,families=families,seeds=[1,2],warm={"enabled":True,"split":"test","calls_per_task":10},profile="full")
    assert reg["enabled"] and reg["graphs_per_source_family"]==2
    assert reg["training_native_calls"]==80 and reg["evaluation_native_calls"]==80 and reg["max_native_calls"]==160
    assert reg["selected_training_ids_by_family"]=={"conv":["c1","c2"],"dense":["d1","d2"]}
    for j in reg["training_jobs"]:
        verify_family_job(reg,j,families,training=True)
        assert set(j["schedule"])==set(j["training_task_ids"])
    for j in reg["evaluation_jobs"]:
        verify_family_job(reg,j,families,training=False)
        assert set(j["task_ids"])=={"ct","dt"}
    with pytest.raises(ValueError):verify_family_job(reg,{**reg["training_jobs"][0],"schedule":["dt"]},families,training=True)

def test_disabled_and_no_unmatched_families():
    tasks,families=fixture()
    kw=dict(families=families,seeds=[1],profile="full")
    warm={"enabled":True,"split":"test","calls_per_task":10}
    assert not family_transfer_contract(tasks,warm={**warm,"enabled":False},**kw)["enabled"]
    assert not family_transfer_contract([t for t in tasks if t.id!="dt"],warm=warm,**kw)["enabled"]
