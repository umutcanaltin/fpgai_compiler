"""Numerically stable joint-likelihood PPO clipping, without proxy rewards."""
import math


def clipped_joint_objective(new_lp,old_lp,advantage,clip):
    """Same signed PPO-Clip objective, evaluated without discarded overflows.

    Positive advantages cap the log-ratio above; negative advantages floor it
    below. A zero advantage contributes exactly zero. Use float64 arithmetic
    for the signed exponential; a genuinely unrepresentable objective is an
    explicit failure, not a silently truncated negative-advantage penalty.
    """
    import torch
    if not math.isfinite(clip) or not 0<clip<1:
        raise ValueError("Invalid PPO clip")
    if new_lp.shape!=old_lp.shape or new_lp.shape!=advantage.shape or not new_lp.numel():
        raise ValueError("Mismatched joint PPO likelihood/advantage")
    if not all(bool(torch.isfinite(x).all()) for x in (new_lp,old_lp,advantage)):
        raise ValueError("Nonfinite original PPO likelihood or advantage")
    delta=new_lp.double()-old_lp.detach().double()
    adv=advantage.detach().double()
    lo,hi=math.log1p(-clip),math.log1p(clip)
    effective=torch.where(adv>0,delta.clamp(max=hi),
                          torch.where(adv<0,delta.clamp(min=lo),torch.zeros_like(delta)))
    # Incorporate magnitude before exponentiation. The zero branch has
    # a finite, constant exponent, so it cannot produce inf*0 gradients.
    nonzero=adv!=0
    magnitude=torch.where(nonzero,adv.abs(),torch.ones_like(adv))
    exponent=torch.where(nonzero,effective+magnitude.log(),torch.zeros_like(effective))
    if not bool(torch.isfinite(exponent).all()) or bool((exponent>math.log(torch.finfo(torch.float64).max)-1e-12).any()):
        raise ValueError("Joint PPO objective exceeds finite numeric range")
    terms=torch.where(nonzero,adv.sign()*exponent.exp(),torch.zeros_like(exponent))
    # Divide before summing to prevent avoidable reduction overflow.
    actor=-(terms/terms.numel()).sum()
    if not bool(torch.isfinite(actor)):
        raise ValueError("Nonfinite joint PPO objective")
    fraction=float(((delta.detach()<lo)|(delta.detach()>hi)).double().mean())
    return actor,fraction
