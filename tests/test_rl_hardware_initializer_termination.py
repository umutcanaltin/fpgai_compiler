"""Source-only termination fixtures; no compiler or vendor evidence."""
from types import SimpleNamespace
import pytest
from rl_environment.evaluation.hardware_initializer_termination import stop_state,termination_summary

class Env:
    def __init__(self):
        self.current=SimpleNamespace(clock_ns=10.,state_sha256="a")
        self.calls=0;self.history=[];self.last_audit=None;self.visited=set()
        self.previews=[]
    def preview_action(self,a):
        self.previews.append(a)
        return SimpleNamespace(clock_ns=a[1],state_sha256="b")

OBS={"action_mask":[1,1],"clock_bounds_ns":[2.,32.]}

def test_stop_can_keep_current_architecture_and_clock():
    e=Env()
    assert stop_state(e,OBS,(0,10.)) is e.current
    assert e.previews==[]
    assert stop_state(e,OBS,(0,9.)).clock_ns==9.
    assert e.previews==[(0,9.)]
    with pytest.raises(ValueError):stop_state(e,OBS,(0,9.001))
    with pytest.raises(ValueError):stop_state(e,{**OBS,"action_mask":[0,1]},(0,10.))
    e.calls=1
    with pytest.raises(ValueError):stop_state(e,OBS,(0,10.))

def test_variable_depth_requires_a_real_stop_or_the_registered_cap():
    stop={"action_index":0,"source_termination":True}
    edit={"action_index":1,"source_termination":False}
    reject={"action_index":2,"accepted":False}
    row=termination_summary([reject,edit,stop],4,require_complete=True)
    assert row["termination"]=="policy_stop" and row["accepted_architecture_edits"]==1
    assert row["recorded_source_draws"]==3
    assert termination_summary([stop],4,require_complete=True)["accepted_architecture_edits"]==0
    assert termination_summary([edit]*4,4,require_complete=True)["termination"]=="depth_cap"
    assert termination_summary([edit],4,require_complete=False)["termination"]=="source_menu_exhausted"
    for trace in ([edit],[stop,edit],[edit]*4+[stop],[{"action_index":0}]):
        with pytest.raises(ValueError):termination_summary(trace,4,require_complete=True)
