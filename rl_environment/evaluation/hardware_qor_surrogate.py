"""Source-only supervised graph QoR baseline, never a native reward oracle.

Train on already independently audited macro training cases. This controls
for using the same expensive labels, not for the policy-dependent sampling
distribution. A separate uniform source-candidate pool is shared by the
random and learned-ranking arms. No test-time fitting or vendor calls.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite, log
import numpy as np

POOL_SIZE=8
EPOCHS=12
BATCH_SIZE=16
HIDDEN=64


def snapshot(observation):
    """Compact original graph and source-only task features; discard feedback."""
    nodes=np.asarray(observation["nodes"],dtype=np.float32)
    mask=np.asarray(observation["node_mask"],dtype=bool)
    edges=np.asarray(observation["edge_index"])
    edge_mask=np.asarray(observation["edge_mask"],dtype=bool)
    g=np.asarray(observation["global"],dtype=np.float32)
    if nodes.ndim!=2 or nodes.shape[1]!=40 or mask.shape!=(len(nodes),) or not mask.any():
        raise ValueError("Invalid source graph feature shape")
    if edges.ndim!=2 or edges.shape[1]!=2 or edge_mask.shape!=(len(edges),) or g.shape!=(20,):
        raise ValueError("Invalid source graph edge/task shape")
    if np.asarray(observation["history_mask"]).any() or g[3]!=0 or g[5]!=0 or g[8]!=0:
        raise ValueError("Supervised initializer cannot see native feedback")
    selected=edges[edge_mask]
    if not np.issubdtype(selected.dtype,np.integer) or (selected.size and
        (selected.min()<0 or selected.max()>=len(mask) or not mask[selected].all())):
        raise ValueError("Invalid source graph endpoints")
    mapping=np.cumsum(mask)-1
    x=np.ascontiguousarray(nodes[mask])
    edge=np.ascontiguousarray(mapping[selected],dtype=np.int64)
    task=np.ascontiguousarray(np.concatenate((g[:3],g[15:20])),dtype=np.float32)
    if not np.isfinite(x).all() or not np.isfinite(task).all():
        raise ValueError("Nonfinite source graph/task")
    return x,edge,task


def _digest_array(h,array):
    a=np.ascontiguousarray(array)
    h.update(json.dumps([a.dtype.str,list(a.shape)],separators=(",",":")).encode())
    h.update(a.tobytes())


@dataclass(frozen=True)
class Sample:
    task_id:str
    state_sha256:str
    source:tuple
    qualified:bool
    latency_ns:float|None


def audited_sample(task,state,source,audit):
    if task.split!="train" or audit["state_sha256"]!=state.state_sha256 or type(audit["qualified"]) is not bool:
        raise ValueError("Surrogate label must belong to original training state")
    if audit.get("evidence")!="E3-HLS-synthesis-report" or audit.get("native_calls_by_audit")!=0 or audit.get("native_invocation_present") is not True:
        raise ValueError("Surrogate requires audited original HLS evidence")
    latency=audit["hls_estimated_latency_ns"]
    if audit["qualified"]:
        if type(latency) not in (int,float) or not isfinite(latency) or latency<=0:
            raise ValueError("Invalid supervised latency label")
    elif latency is not None:raise ValueError("Unqualified design cannot have latency label")
    return Sample(task.id,state.state_sha256,source,audit["qualified"],latency)


def fit(samples,*,seed,reference_ns):
    """Deterministic CPU training on complete original source states only."""
    import torch
    from torch import nn
    if not samples or type(seed) is not int or not isfinite(reference_ns) or reference_ns<=0:
        raise ValueError("Invalid supervised training contract")
    if not any(s.qualified for s in samples):
        raise ValueError("No qualified macro-training labels for latency surrogate")
    if any(not isinstance(s,Sample) or type(s.qualified) is not bool or
           (s.qualified and (s.latency_ns is None or not isfinite(s.latency_ns) or s.latency_ns<=0)) or
           (not s.qualified and s.latency_ns is not None) for s in samples):
        raise ValueError("Invalid supervised training labels")
    class GraphQoR(nn.Module):
        def __init__(self):
            super().__init__()
            self.node=nn.Linear(40,HIDDEN)
            self.layers=nn.ModuleList(nn.Linear(HIDDEN*3,HIDDEN) for _ in range(2))
            self.head=nn.Sequential(nn.Linear(HIDDEN*2+9,HIDDEN),nn.ReLU(),nn.Linear(HIDDEN,2))
        def forward(self,source):
            x,e,g=source
            h=torch.relu(self.node(torch.as_tensor(x)))
            edge=torch.as_tensor(e,dtype=torch.long)
            src,dst=edge[:,0],edge[:,1]
            for layer in self.layers:
                # Directed producer/consumer channels remain separate.
                inc=torch.zeros_like(h).index_add(0,dst,h[src])
                out=torch.zeros_like(h).index_add(0,src,h[dst])
                ones=torch.ones(len(src),dtype=h.dtype)
                ideg=torch.zeros(len(h),dtype=h.dtype).index_add(0,dst,ones).clamp(min=1)
                odeg=torch.zeros(len(h),dtype=h.dtype).index_add(0,src,ones).clamp(min=1)
                h=torch.relu(layer(torch.cat((h,inc/ideg[:,None],out/odeg[:,None]),dim=1))+h)
            return self.head(torch.cat((h.mean(0),h.max(0).values,torch.as_tensor(g),
                                        torch.tensor([log(1+len(h))/8.],dtype=h.dtype))))
    corpus=sha256()
    for s in samples:
        corpus.update(json.dumps([s.task_id,s.state_sha256,s.qualified,s.latency_ns],separators=(",",":")).encode())
        for arr in s.source:_digest_array(corpus,arr)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=GraphQoR()
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
        rng=np.random.default_rng(seed)
        for _ in range(EPOCHS):
            order=rng.permutation(len(samples))
            for start in range(0,len(samples),BATCH_SIZE):
                batch=[samples[int(i)] for i in order[start:start+BATCH_SIZE]]
                prediction=torch.stack([model(s.source) for s in batch])
                label=torch.tensor([float(s.qualified) for s in batch],dtype=prediction.dtype)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(prediction[:,0],label)
                indices=[i for i,s in enumerate(batch) if s.qualified]
                if indices:
                    target=torch.tensor([log(batch[i].latency_ns/reference_ns) for i in indices],dtype=prediction.dtype)
                    loss=loss+torch.nn.functional.smooth_l1_loss(prediction[indices,1],target)
                if not bool(torch.isfinite(loss)):raise ValueError("Nonfinite surrogate loss")
                optimizer.zero_grad(set_to_none=True);loss.backward()
                if not bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(),5.))):
                    raise ValueError("Nonfinite surrogate gradient")
                optimizer.step()
        model.eval()
        for parameter in model.parameters():parameter.requires_grad_(False)
    receipt={"training_corpus_sha256":corpus.hexdigest(),"weights_sha256":model_digest(model),
             "training_samples":len(samples),"qualified_training_samples":sum(s.qualified for s in samples),
             "epochs":EPOCHS,"batch_size":BATCH_SIZE,"hidden":HIDDEN,"reference_ns":float(reference_ns),
             "additional_native_training_calls":0,"original_training_labels_reused":True,
             "test_time_training":False}
    return model,receipt


def model_digest(model):
    h=sha256()
    for name,value in sorted(model.state_dict().items()):
        a=value.detach().cpu().numpy()
        if not np.isfinite(a).all():raise ValueError("Nonfinite surrogate weights")
        h.update(name.encode());_digest_array(h,a)
    return h.hexdigest()


def score(model,source,reference_ns):
    import torch
    with torch.no_grad():
        raw=model(source)
        if not bool(torch.isfinite(raw).all()):raise ValueError("Nonfinite surrogate output")
        p=float(torch.sigmoid(raw[0]))
        # model predicts log(latency/reference); no exponential overflow.
        utility=p*float(torch.sigmoid(-raw[1]))
        return {"predicted_feasible_probability":p,"predicted_log_latency_over_reference":float(raw[1]),
                "ranking_utility":utility,"prediction_not_native_evidence":True}
