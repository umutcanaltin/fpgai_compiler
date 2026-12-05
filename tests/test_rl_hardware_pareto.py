import pytest
from rl_environment.evaluation.hardware_pareto import frontier, compare_frontiers, RESOURCES


def trial(name, latency, lut):
    return {"qualified": latency is not None, "qualified_latency_ns": latency,
            "native_state_sha256": name,
            "original_audit": {"original_hls_resource_consumed": dict(zip(RESOURCES, (lut, 10, 1, 1, 0))),
                               "resource_caps": dict(zip(RESOURCES, (100, 100, 10, 10, 0)))}}


def test_pareto_nondominated_and_duplicate_vectors():
    points = frontier([trial("a", 100, 20), trial("b", 200, 10), trial("c", 200, 30),
                       trial("d", 100, 20), trial("e", None, 0)])
    assert len(points) == 2
    assert points[0]["state_sha256s"] == ["a", "d"]
    assert points[1]["state_sha256s"] == ["b"]


def test_pareto_coverage_keeps_infeasibility_and_ties():
    a = frontier([trial("a", 100, 20)])
    b = frontier([trial("b", 100, 20)])
    assert compare_frontiers(a, b)["candidate_weak_coverage_of_baseline"] == 1.
    assert compare_frontiers(a, b)["candidate_strict_coverage_of_baseline"] == 0.
    assert compare_frontiers(a, [])["candidate_weak_coverage_of_baseline"] == 0.
    assert compare_frontiers(a, [])["baseline_weak_coverage_of_candidate"] is None
    assert compare_frontiers([], [])["both_feasible"] is False


def test_pareto_rejects_malformed_qualified_resource():
    with pytest.raises(ValueError, match="exceeds cap"):
        frontier([trial("a", 100, 101)])
