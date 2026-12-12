"""Pure source-feature tests; no vendor calls or predicted QoR."""
from types import SimpleNamespace as NS
from math import log1p
import pytest
from rl_environment.environments.hardware_contract_features import contract_features


def fixture():
    tensors = [NS(name=n, shape=(1, 4)) for n in ("x", "a", "b", "y")]
    ops = [NS(name="p",inputs=("x",),outputs=("a",)),
           NS(name="q",inputs=("a",),outputs=("b",)),
           NS(name="r",inputs=("a","b"),outputs=("y",))]
    model = NS(tensors=tensors,operators=ops,inputs=("x",),outputs=("y",))
    lowered = NS(operators=[NS(name=o.name, architecture=NS(precision_bits=16),
              iteration_shape=(3,5), tile_shape=(2,4), replica_count=1,
              pe_count=2, simd_lanes=2) for o in ops])
    return model, lowered


def test_last_reader_and_lowered_tile_geometry():
    model, lowered = fixture()
    tensors, ops = contract_features(model, lowered)
    assert tensors[1][:3] == (.25,.75,.5)
    assert tensors[1][3] == pytest.approx(log1p(2)/16)
    assert tensors[1][4] == pytest.approx(log1p(64)/16)
    assert tensors[0][-2:] == (1.,0.)
    assert tensors[-1][-2:] == (0.,1.)
    assert tensors[-1][1] == 1.
    assert ops[0] == pytest.approx((log1p(4)/16,log1p(8)/16,1.,log1p(4)/16))


def test_wrong_lowered_order_fails_closed():
    model, lowered = fixture()
    lowered.operators.reverse()
    with pytest.raises(ValueError,match="order disagrees"):
        contract_features(model, lowered)


def test_masked_policy_invariant_to_contract_columns():
    pytest.importorskip("gymnasium")
    torch = pytest.importorskip("torch")
    import numpy as np
    from rl_environment.agents.hardware_agent import SharedHardwareGraphPolicy
    from rl_environment.environments.hardware_gym import MAX_NODES, NODE_FEATURES, MAX_EDGES
    torch.manual_seed(7)
    policy = SharedHardwareGraphPolicy(hidden=16, use_contract_features=False)
    obs = {"nodes": np.zeros((MAX_NODES,NODE_FEATURES),np.float32),
           "node_mask": np.zeros(MAX_NODES,np.int8),
           "edge_index": np.zeros((MAX_EDGES,2),np.int32),
           "edge_mask": np.zeros(MAX_EDGES,np.int8)}
    obs["node_mask"][:2] = 1
    obs["nodes"][0,0] = 1
    obs["nodes"][1,1] = 1
    obs["nodes"][1,13] = 1
    obs["edge_index"][0] = (0,1)
    obs["edge_mask"][0] = 1
    _, before = policy._graph(obs)
    obs["nodes"][0,13:20] = .7
    obs["nodes"][1,36:40] = .9
    _, after = policy._graph(obs)
    assert torch.equal(before,after)
    obs["nodes"][1,13] = 0
    _, changed = policy._graph(obs)
    assert not torch.equal(after,changed)


def test_contract_ablation_masks_all_rows_without_mutating_observation():
    pytest.importorskip("gymnasium")
    torch = pytest.importorskip("torch")
    import numpy as np
    from rl_environment.agents.hardware_agent import SharedHardwareGraphPolicy
    from rl_environment.environments.hardware_gym import MAX_NODES,NODE_FEATURES,MAX_EDGES
    torch.manual_seed(11)
    policy=SharedHardwareGraphPolicy(hidden=16,use_contract_features=False)
    obs={"nodes":np.zeros((MAX_NODES,NODE_FEATURES),np.float32),
         "node_mask":np.zeros(MAX_NODES,np.int8),
         "edge_index":np.zeros((MAX_EDGES,2),np.int32),
         "edge_mask":np.zeros(MAX_EDGES,np.int8)}
    obs["node_mask"][:5]=1
    obs["nodes"][:3,0]=1
    obs["nodes"][3:5,1]=1
    obs["nodes"][3:5,13]=1
    _,before=policy._graph(obs)
    obs["nodes"][:3,13:20]=.4
    obs["nodes"][3:5,36:40]=.8
    original=obs["nodes"].copy()
    _,after=policy._graph(obs)
    assert torch.equal(before,after)
    assert np.array_equal(obs["nodes"],original)
    obs["nodes"][4,13]=0
    _,changed=policy._graph(obs)
    assert not torch.equal(after,changed)
