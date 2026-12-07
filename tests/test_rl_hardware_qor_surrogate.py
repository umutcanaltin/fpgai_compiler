"""CPU-only supervised graph baseline tests; no hardware labels or vendor calls."""
from types import SimpleNamespace
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from rl_environment.evaluation.hardware_qor_surrogate import snapshot,Sample,fit,score,model_digest,audited_sample


def observation():
    nodes=np.zeros((4,40),np.float32);nodes[0,0]=1;nodes[1,1]=1;nodes[2,0]=1
    return {"nodes":nodes,"node_mask":np.array([1,1,1,0]),"edge_index":np.array([[0,1],[1,2],[0,0]]),
            "edge_mask":np.array([1,1,0]),"global":np.zeros(20,np.float32),"history_mask":np.zeros(3,np.int8)}


def test_source_snapshot_excludes_history_and_padding():
    obs=observation();obs["global"][0]=.5;obs["global"][4]=1.
    x,e,g=snapshot(obs)
    assert x.shape==(3,40) and e.tolist()==[[0,1],[1,2]] and g.shape==(8,) and g[0]==.5
    obs["history_mask"][0]=1
    with pytest.raises(ValueError,match="feedback"):snapshot(obs)
    obs=observation();obs["edge_index"][0]=[0,3]
    with pytest.raises(ValueError,match="endpoints"):snapshot(obs)


def test_same_seed_replays_frozen_training_and_no_qualified_labels():
    source=snapshot(observation())
    labels=[Sample("train","a",source,True,100.),Sample("train","b",source,False,None)]
    threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        model,receipt=fit(labels,seed=11,reference_ns=100.)
        again,other=fit(labels,seed=11,reference_ns=100.)
        assert receipt==other and model_digest(model)==model_digest(again)
        assert score(model,source,100.)==score(again,source,100.)
        assert receipt["training_samples"]==2 and receipt["additional_native_training_calls"]==0
        assert all(not p.requires_grad for p in model.parameters())
        with pytest.raises(ValueError,match="No qualified"):fit(labels[1:],seed=11,reference_ns=100.)
    finally:torch.set_num_threads(threads)


def test_heldout_and_invalid_label_rejected():
    state=SimpleNamespace(state_sha256="a")
    audit={"state_sha256":"a","qualified":True,"evidence":"E3-HLS-synthesis-report",
           "native_calls_by_audit":0,"native_invocation_present":True,"hls_estimated_latency_ns":10.}
    source=snapshot(observation())
    with pytest.raises(ValueError):audited_sample(SimpleNamespace(id="x",split="test"),state,source,audit)
    assert audited_sample(SimpleNamespace(id="x",split="train"),state,source,audit).latency_ns==10.
    with pytest.raises(ValueError):audited_sample(SimpleNamespace(id="x",split="train"),state,source,{**audit,"qualified":False})
