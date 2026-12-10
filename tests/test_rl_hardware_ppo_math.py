"""CPU numerical regression for joint PPO likelihood clipping."""
import pytest
torch=pytest.importorskip("torch")
from rl_environment.agents.hardware_ppo_math import clipped_joint_objective


def test_matches_original_objective_and_gradient():
    new=torch.tensor([-.2,.7,.01,-.4],dtype=torch.float64,requires_grad=True)
    old=torch.zeros_like(new);adv=torch.tensor([1.,-2.,3.,-4.],dtype=torch.float64)
    ratio=(new-old).exp()
    expected=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
    grad,=torch.autograd.grad(expected,new)
    actual,fraction=clipped_joint_objective(new,old,adv,.2)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual,new)[0],grad)
    assert fraction==pytest.approx(.5)


def test_large_discarded_ratios_and_zero_advantage_remain_finite():
    new=torch.tensor([10000.,10000.,-10000.],requires_grad=True)
    actual,fraction=clipped_joint_objective(new,torch.zeros_like(new),torch.tensor([2.,0.,-3.]),.2)
    assert actual.item()==pytest.approx(0.,abs=1e-12)
    actual.backward()
    torch.testing.assert_close(new.grad,torch.zeros_like(new))
    assert fraction==1.


def test_unrepresentable_negative_penalty_is_not_silently_clipped():
    new=torch.tensor([1000.],requires_grad=True)
    with pytest.raises(ValueError,match="finite numeric range"):
        clipped_joint_objective(new,torch.zeros_like(new),torch.tensor([-1.]),.2)
    with pytest.raises(ValueError,match="Nonfinite"):
        clipped_joint_objective(torch.tensor([float("nan")]),torch.zeros_like(new),torch.tensor([1.]),.2)
