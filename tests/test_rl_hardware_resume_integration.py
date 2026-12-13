"""Real compiler/Gym/optimizer continuation with CPU-only synthetic receipts.

This test deliberately substitutes the vendor boundary. It verifies
journal/optimizer/RNG mechanics, never HLS feasibility or measured QoR.
"""
from pathlib import Path
import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("gymnasium")
pytest.importorskip("torch")

from examples.make_hw_rl_scenario_demo import make_demo_catalog
from rl_environment.experiments import hardware_campaign as campaign
from rl_environment.infrastructure import hardware_native
from rl_environment.environments.hardware_space import RESOURCE_NAMES


def _fixture_audit(case, state, samples):
    case = Path(case)
    assert (case / "CPU_FIXTURE_NOT_NATIVE").is_file()
    plan = hardware_native.planned_case(state, samples)
    consumed = dict(zip(RESOURCE_NAMES, (10, 10, 1, 1, 0)))
    # Arbitrary deterministic fixture value, NOT a hardware observation.
    cycles = 50 + int(state.state_sha256[:4], 16) % 40
    return {
        "schema": hardware_native.AUDIT_SCHEMA,
        "state_sha256": state.state_sha256,
        "functional_sha256": state.functional_sha256,
        "source_cpp_sha256": plan["cpp_sha256"],
        "sample_sha256": plan["sample_sha256"],
        "case": str(case.absolute()),
        "requested_clock_ns": state.clock_ns,
        "native_calls_by_audit": 0,
        "native_invocation_present": True,
        "reward": None, "qualified": True, "gate_failures": [],
        "board_qualified": False,
        "original_vitis_completed_successfully": True,
        "csim_passed": True, "csim_max_absolute_error": 0.,
        "hls_worst_case_cycles": cycles,
        "raw_hls_worst_case_cycles": cycles,
        "hls_estimated_latency_ns": cycles * state.clock_ns,
        "hls_timing": {"hls_timing_feasible": True, "hls_estimated_clock_ns": 10.},
        "evidence": "E3-HLS-synthesis-report",
        "original_hls_resource_consumed": consumed,
        "resource_caps": dict(zip(RESOURCE_NAMES, state.resource_caps)),
    }


@pytest.mark.parametrize("method", ["actor_critic", "ppo", "random"])
def test_split_campaign_matches_uninterrupted_cpu_fixture(tmp_path, monkeypatch, method):
    manifest = make_demo_catalog(tmp_path / "catalog", clock_ns=32.)
    tasks = tuple(t for t in campaign.read_tasks(manifest)
                  if t.id == "train_dense_mlp")
    assert len(tasks) == 1
    attempted = []

    def fixture_execute(case, state, samples, **kwargs):
        case = Path(case)
        case.mkdir()
        (case / "CPU_FIXTURE_NOT_NATIVE").write_text("not vendor evidence")
        attempted.append(case)
        return _fixture_audit(case, state, samples)

    monkeypatch.setattr(campaign, "_source_revision", lambda: "a"*40)
    monkeypatch.setattr(hardware_native, "execute_native_case", fixture_execute)
    monkeypatch.setattr(hardware_native, "audit_native_case", _fixture_audit)
    monkeypatch.setattr(campaign, "audit_native_case", _fixture_audit)

    plan = campaign.campaign_plan(
        tasks=tasks, split="train", method=method, episodes=2,
        calls_per_episode=2, total_authorized_calls=None, seed=111,
        evaluation=False, checkpoint=None, hidden=16, ppo_epochs=2,
        ppo_clip=.2, network_regime="same", clock_regime="fixed",
        reward_mode="dense_latency")
    common = dict(tasks=tasks, plan=plan, checkpoint=None,
                  vitis="CPU_FIXTURE_NEVER_VENDOR", timeout=1,
                  stochastic_evaluation=False)
    continuous = tmp_path / "continuous"
    segmented = tmp_path / "segmented"

    campaign.run_campaign(**common, output_root=continuous, authorized_calls=4)
    partial = campaign.run_campaign(**common, output_root=segmented,
                                    authorized_calls=2, stop_after_episodes=1)
    assert partial["status"] == "PAUSED_AT_COMPLETED_EPISODE_BOUNDARY"
    assert partial["remaining_native_calls"] == 2
    assert len(attempted) == 6
    first_case = segmented / "episodes" / "episode_000000" / "episode_000000" / "case_0000"
    marker = first_case / "CPU_FIXTURE_NOT_NATIVE"
    old_stat = marker.stat().st_mtime_ns
    campaign.run_campaign(**common, output_root=segmented, authorized_calls=2, resume=True)
    assert len(attempted) == len(set(attempted)) == 8
    assert marker.stat().st_mtime_ns == old_stat
    for root in (continuous, segmented):
        # This audit uses the explicitly patched CPU-only fixture boundary.
        assert campaign.audit_campaign(root=root, tasks=tasks)["status"] == "AUDITED_COMPLETE"

    def observations(root):
        return [{k: v for k, v in row.items() if k != "native_case"}
                for row in campaign._read_jsonl(root / "trials.jsonl")]

    assert observations(continuous) == observations(segmented)
    if method in ("actor_critic", "ppo"):
        files = [root / "training_state" / "episode_000001" / "training_tensors.npz"
                 for root in (continuous, segmented)]
        with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
            assert set(a.files) == set(b.files)
            assert all(np.array_equal(a[k], b[k]) for k in a.files)
