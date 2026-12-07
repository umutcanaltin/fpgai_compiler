"""CPU protocol fixtures, not native evidence."""
from types import SimpleNamespace
import pytest
import numpy as np
from rl_environment.evaluation.hardware_warm_start import warm_start_contract,source_initialize,coordinate_refinement


def test_registration_exact_budget_and_separate_smoke():
    tasks=[SimpleNamespace(id=n,split=s,trained_mnist_directory=None) for n,s in (("t","train"),("a","test"),("b","test"))]
    args=dict(profile="full",clock_regime="search",reward_mode="dense_latency",seeds=[1,2],tasks=tasks,calls=10)
    r=warm_start_contract(**args)
    assert r["evaluation_native_calls"]==560 and len(r["jobs"])==20
    assert r["macro_training_native_calls"]==20 and r["max_native_calls"]==580
    assert r["extended_cold_calls_per_task"]==30
    app=SimpleNamespace(id="app",split="test",trained_mnist_directory="/fixture")
    expanded=warm_start_contract(**{**args,"tasks":[*tasks,app]})
    assert expanded["primary_task_ids"]==["a","b"] and expanded["secondary_application_task_ids"]==["app"]
    assert expanded["application_native_calls"]==280 and expanded["macro_training_native_calls"]==20
    assert all(j["task_ids"]==["a","b","app"] for j in expanded["jobs"])
    with pytest.raises(ValueError,match="cannot enter"):warm_start_contract(**{**args,"tasks":[*tasks,SimpleNamespace(id="bad",split="train",trained_mnist_directory="/fixture")]})
    assert all(j["schedule"]==["t"]*10 for j in r["macro_training_jobs"])
    assert all(j["task_ids"]==["a","b"] and j["native_calls"]==2*j["calls_per_task"] for j in r["jobs"])
    assert {j["calls_per_task"] for j in r["jobs"] if j["arm"].startswith("cold_")}=={30}
    smoke_tasks=[SimpleNamespace(id=n,split=s,trained_mnist_directory=None) for n,s in (("t","train"),("v","validation"))]
    smoke=warm_start_contract(**{**args,"profile":"smoke","tasks":smoke_tasks,"calls":4})
    assert smoke["split"]=="validation" and smoke["evaluation_native_calls"]==96
    assert smoke["macro_training_native_calls"]==8 and smoke["max_native_calls"]==104
    assert not smoke["requires_separate_warm_smoke"] and r["requires_separate_warm_smoke"]
    for change in ({"reward_mode":"dense_frequency"},{"clock_regime":"fixed"}):
        assert warm_start_contract(**{**args,**change})["max_native_calls"]==0


class FakeEnv:
    def __init__(self):
        self.current=SimpleNamespace(state_sha256="0",clock_ns=10.)
        self.calls=0;self.history=[];self.last_audit=None;self.visited=set()
        self.offers=[None,None]
    def _observation(self):
        return {"action_mask":np.array([1,1]),"clock_bounds_ns":[2.,32.]}
    def preview_action(self,a):
        if a[0]==0:raise ValueError("No-op architecture-clock fixture")
        return SimpleNamespace(state_sha256=str(int(self.current.state_sha256)+1),clock_ns=float(a[1]))
    def step(self,*a):raise AssertionError("Native step called during source initialization")


class Agent:
    def ranked_frozen_actions(self,obs):return [(0,10.),(1,8.)]


def test_source_only_multi_edit_and_clock():
    e=FakeEnv();state,trace=source_initialize(e,Agent(),e._observation(),edits=4)
    assert state.state_sha256=="4" and state.clock_ns==8.
    assert [r["before_state_sha256"] for r in trace]==["0","1","2","3"]
    assert e.calls==0 and not e.history and not e.visited
    assert all(r["proposal_rank"]==2 for r in trace)
    e.calls=1
    with pytest.raises(ValueError):source_initialize(e,Agent(),e._observation(),edits=1)


def test_same_seed_same_refinement_rule():
    a,b=FakeEnv(),FakeEnv()
    x=coordinate_refinement(a,a._observation(),np.random.default_rng(42))
    y=coordinate_refinement(b,b._observation(),np.random.default_rng(42))
    assert x==y
