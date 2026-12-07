"""CPU macro trajectory fixture; no HLS labels or native calls."""
from dataclasses import dataclass
from types import SimpleNamespace
import pytest
from rl_environment.evaluation.hardware_warm_start import sampled_source_initialize

@dataclass(frozen=True)
class Tape:
    log_probability:float
    entropy:float
    value:float
    source_action_index:int
    sampled_clock_fraction:object=None
    rejected_proposal_tapes:tuple=()
    source_macro_prefix_tapes:tuple=()

class Env:
    def __init__(self):
        self.current=SimpleNamespace(state_sha256="0",clock_ns=10.)
        self.calls=0;self.history=[];self.last_audit=None;self.visited=set()
        self.offers=[None,None]
    def _observation(self):return {}
    def preview_action(self,a):
        return SimpleNamespace(state_sha256=str(int(self.current.state_sha256)+1),clock_ns=a[1])
    def step(self,*a):raise AssertionError("Native call forbidden")

class Agent:
    def __init__(self,indices):self.indices=iter(indices);self.n=0
    def choose(self,obs,*,training,sample):
        assert training and sample
        i=next(self.indices);self.n+=1
        return (i,8.),Tape(-float(self.n),float(self.n),100.+self.n,i)

def test_joint_log_probability_and_initial_critic():
    e=Env()
    state,trace,tape=sampled_source_initialize(e,Agent([0,1,1]),{},edits=2)
    assert state.state_sha256=="2"
    assert [r["accepted"] for r in trace]==[False,True,True]
    assert tape.log_probability==-6. and tape.entropy==6.
    assert tape.value==101. and tape.source_action_index==1
    assert len(tape.source_macro_prefix_tapes)==2
    assert e.calls==0 and not e.history and not e.visited

def test_exhaustion_cannot_authorize_native_label():
    e=Env()
    with pytest.raises(RuntimeError,match="no native evaluation"):
        sampled_source_initialize(e,Agent([0]*64),{},edits=1)
    assert e.calls==0 and not e.history


def test_sampled_policy_can_stop_early_and_stop_likelihood_is_retained():
    e=Env()
    e._observation=lambda:{"action_mask":[1,1],"clock_bounds_ns":[2.,32.]}
    state,trace,tape=sampled_source_initialize(e,Agent([1,0]),e._observation(),edits=4,allow_stop=True)
    assert state.state_sha256=="1" and state.clock_ns==8.
    assert [r["source_termination"] for r in trace]==[False,True]
    assert tape.log_probability==-3. and tape.value==101. and tape.source_action_index==0
    assert len(tape.source_macro_prefix_tapes)==1 and e.calls==0
