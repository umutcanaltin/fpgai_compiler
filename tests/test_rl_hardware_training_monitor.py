"""CPU-only journal visualization fixtures; no native evidence."""
import json
import pytest
from rl_environment.experiments.hardware_training_monitor import read_job, render, discover, main, reward_description


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value)+"\n")


def journal(tmp_path):
    job=tmp_path/"job"
    write(job/"campaign.json",{"method":"actor_critic","seed":111,"split":"train","evaluation":False,
        "clock_regime":"search","reward_mode":"dense_latency","reward_reference_ns":10000.,
        "original_vitis_calls_per_episode":2,"episodes":2})
    rows=[{"episode":0,"step":0,"task_id":"a","qualified":True,"reward":.3},
          {"episode":0,"step":1,"task_id":"a","qualified":False,"reward":-.05},
          {"episode":1,"step":0,"task_id":"b","qualified":True,"reward":.7}]
    (job/"trials.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows)+'{"episode":')
    write(job/"episodes.jsonl",{"episode":0,"task_id":"a","native_calls":2,"reward_sum":.25,
        "gradient_receipt":{"total_optimizer_updates":1,"gradient_epochs":[{"loss":.12}]}})
    return job


def test_partial_episode_only_contributes_step_rewards(tmp_path):
    job=journal(tmp_path)
    data=read_job(job)
    assert len(data["steps"])==3
    assert len(data["episodes"])==1
    assert data["episodes"][0]["episode_return"]==.25
    assert data["episodes"][0]["rolling_20_return"]==.25
    assert data["episodes"][0]["loss"]==.12
    assert data["steps"][0]["vendor_seconds"] is None
    assert "0.005" in reward_description("dense_latency",10000.)
    assert "qualified requested clock period" in reward_description("dense_frequency",10.)
    assert "previous best" in reward_description("best_improvement",None)
    assert "Reward at each audited native step" in render(data,[job],15)


def test_wrong_episode_return_fails_instead_of_plotting(tmp_path):
    job=journal(tmp_path)
    write(job/"episodes.jsonl",{"episode":0,"task_id":"a","native_calls":2,"reward_sum":1.})
    with pytest.raises(ValueError,match="does not match"):
        read_job(job)


def test_discovery_ignores_frozen_and_writes_only_external_dashboard(tmp_path):
    root=tmp_path/"evidence"
    job=journal(root)
    write(root/"frozen"/"campaign.json",{"method":"ppo","seed":111,"split":"test","evaluation":True})
    before={str(p.relative_to(root)):p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert discover(root)==[job]
    output=tmp_path/"dashboard"
    assert main(["--root",str(root),"--output",str(output)])==0
    assert (output/"index.html").is_file()
    assert "episode_return" in (output/"episodes.csv").read_text()
    assert len(list((output/"jobs").glob("*/index.html")))==1
    assert "jobs/" in (output/"index.html").read_text()
    assert before=={str(p.relative_to(root)):p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit):
        main(["--root",str(root),"--output",str(root/"bad")])


def test_macro_terminal_reward_and_original_time(tmp_path):
    job=tmp_path/"macro"
    write(job/"job.json",{"schema":"fpgai-research/rl-terminal-macro-training/v1",
        "job":{"seed":111,"schedule":["train_a","train_b"]},
        "reward_mode":"dense_latency","reward_reference_ns":10000.})
    case=job/"episode_000000"/"case"
    write(case/"vitis_invocation.json",{"started_utc":"2026-12-13T10:00:00+00:00","duration_seconds":32.5})
    write(case.parent/"trial.json",{"episode":0,"task_id":"train_a","reward":.5,"native_case":str(case),
        "native_audit":{"qualified":True,"hls_estimated_latency_ns":1000.,"requested_clock_ns":10.},
        "gradient":{"total_optimizer_updates":3,"gradient_epochs":[{"loss":.2}]}})
    data=read_job(job)
    assert data["episodes"][0]["episode_return"]==.5
    assert data["episodes"][0]["elapsed_wall_seconds_at_native_end"]==32.5
    assert data["episodes"][0]["cumulative_vendor_seconds"]==32.5
    assert data["episodes"][0]["optimizer_updates"]==3
