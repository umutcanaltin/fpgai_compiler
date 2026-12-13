"""Export audited completed-episode training prefixes, with no vendor calls.

A prefix is explicitly provisional; never use it to certify a complete study.
Only closed episode boundaries are admitted. Original evidence stays immutable.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from .hardware_experiment import _rebuild, _full_acceptance, _case_tool_identity, audit_job
from .hardware_campaign import _boundary_progress, _read_jsonl, _regular_file, _write_json_new
from .hardware_warm_recovery import exclusive_job
from .hardware_report import _csv
from ..evaluation.hardware_episodic_tables import episode_tables, window_tables
from ..infrastructure.hardware_retention import verify_retention_receipt


def export(saved, ident, output):
    tasks=_rebuild(saved)
    by_id={j["id"]:j for j in saved["jobs"]}
    if ident not in by_id:
        raise ValueError("Unknown preregistered job")
    job=by_id[ident]; p=job["plan"]; root=Path(job["root"])
    if p["split"]!="train" or p["evaluation"] or p["method"] not in ("actor_critic","reinforce","ppo"):
        raise ValueError("Only original learned training jobs")
    output=Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink() or output.resolve()!=output or output.is_relative_to(Path(saved["root"]).absolute()):
        raise ValueError("Fresh export directory outside the native study required")
    with exclusive_job(saved["root"],"main_study"):
        metadata=json.loads(_regular_file(root/"campaign.json").read_text())
        for key,value in p.items():
            if key not in ("source_only_plan","native_execution_authorized") and metadata.get(key)!=value:
                raise ValueError("Original job differs from preregistration: "+key)
        if metadata.get("stochastic_evaluation") is not job["stochastic_evaluation"]:
            raise ValueError("Original evaluation sampling differs")
        acceptance=_full_acceptance(saved,tasks)
        complete=(root/"summary.json").is_file()
        if complete:
            verdict=audit_job(job,tasks)
            count=p["episodes"]; calls=verdict["original_native_cases_replayed"]
        else:
            count,calls,_=_boundary_progress(root,p,tasks=tasks)
        trials=_read_jsonl(root/"trials.jsonl")
        episodes=_read_jsonl(root/"episodes.jsonl")
        if len(episodes)!=count or len(trials)!=calls:
            raise ValueError("Audited episode prefix changed")
        if acceptance and _case_tool_identity(trials)!=acceptance["tool_identity"]:
            raise ValueError("Original tool identity differs from accepted smoke")
        retained=discarded=0
        for t in trials:
            case=Path(t["native_case"])
            receipt=verify_retention_receipt(case)
            retained+=receipt["retained_case_bytes_before_receipt"]+(case/"hardware_retention.json").stat().st_size
            discarded+=receipt["discarded_regular_file_bytes"]
        er,sr=episode_tables(job,episodes,trials,allow_completed_prefix=True)
        output.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=output.parent,prefix=".episodic-export-") as tmp:
            stage=Path(tmp)/"bundle";stage.mkdir()
            _csv(stage/"paper_episode_rewards.csv",er)
            _csv(stage/"paper_episode_anytime.csv",sr)
            _csv(stage/"paper_episode_blocks.csv",window_tables(er))
            manifest={"schema":"fpgai-research/rl-episode-prefix-export/v1",
                "job":ident,"source_revision_sha":saved["source_revision_sha"],
                "status":"AUDITED_COMPLETE_JOB" if complete else "AUDITED_COMPLETED_EPISODE_PREFIX_PROVISIONAL",
                "completed_episodes":count,"registered_episodes":p["episodes"],
                "original_native_calls":calls,"compacted_cases":len(trials),
                "retained_case_bytes":retained,"discarded_case_bytes":discarded,
                "vendor_calls_by_export":0,"complete_paper_study_certified":False,
                "files_sha256":{x.name:sha256(x.read_bytes()).hexdigest() for x in sorted(stage.iterdir())}}
            _write_json_new(stage/"manifest.json",manifest)
            if output.exists() or output.is_symlink():raise FileExistsError("Export output appeared")
            stage.rename(output)
    return manifest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan-file",required=True)
    p.add_argument("--job",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args(argv)
    try:
        saved=json.loads(_regular_file(Path(a.plan_file)).read_text())
        print(json.dumps(export(saved,a.job,a.output),indent=2,sort_keys=True,allow_nan=False))
        return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as e:
        print(f"Episodic export stopped: {e}",file=sys.stderr)
        return 2

if __name__=="__main__":
    raise SystemExit(main())
