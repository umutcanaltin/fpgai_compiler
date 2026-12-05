"""Descriptive Pareto analysis of independently audited qualified HLS trials.

Never combine different task/part/seed objectives into a global frontier.
No hypervolume reference, predicted QoR, or imputed infeasible latency.
"""
from math import isfinite

RESOURCES = ("lut", "ff", "dsp", "bram_18k", "uram")
OBJECTIVES = ("qualified_latency_ns", *RESOURCES)


def objective_vector(trial):
    if type(trial.get("qualified")) is not bool:
        raise ValueError("Expected typed qualification label")
    latency = trial["qualified_latency_ns"]
    if not trial["qualified"]:
        if latency is not None:
            raise ValueError("Infeasible trial has qualified latency")
        return None
    if type(latency) not in (int, float) or not isfinite(latency) or latency <= 0:
        raise ValueError("Invalid qualified latency")
    audit = trial["original_audit"]
    used, caps = audit["original_hls_resource_consumed"], audit["resource_caps"]
    if set(used) != set(RESOURCES) or set(caps) != set(RESOURCES):
        raise ValueError("Incomplete five-resource objective vector")
    if any(type(used[k]) is not int or type(caps[k]) is not int
           or not 0 <= used[k] <= caps[k] for k in RESOURCES):
        raise ValueError("Qualified resource vector exceeds cap or is malformed")
    return (latency, *(used[k] for k in RESOURCES))


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def frontier(trials):
    """Return unique nondominated objective tuples, retaining all state IDs."""
    points = {}
    for trial in trials:
        vector = objective_vector(trial)
        if vector is not None:
            points.setdefault(vector, []).append(trial["native_state_sha256"])
    return [{"objectives": list(v), "state_sha256s": sorted(set(ids))}
            for v, ids in sorted(points.items())
            if not any(dominates(other, v) for other in points)]


def compare_frontiers(a, b):
    """Weak coverage (equal vectors count), plus strict dominance separately."""
    av, bv = [p["objectives"] for p in a], [p["objectives"] for p in b]
    def coverage(left, right, strict):
        if not right:
            return None
        def covers(x, y):
            return dominates(x, y) if strict else all(v <= w for v, w in zip(x, y))
        return sum(any(covers(x, y) for x in left) for y in right) / len(right)
    return {
        "baseline_frontier_size": len(av), "candidate_frontier_size": len(bv),
        "candidate_weak_coverage_of_baseline": coverage(bv, av, False),
        "baseline_weak_coverage_of_candidate": coverage(av, bv, False),
        "candidate_strict_coverage_of_baseline": coverage(bv, av, True),
        "baseline_strict_coverage_of_candidate": coverage(av, bv, True),
        "both_feasible": bool(av and bv),
    }
