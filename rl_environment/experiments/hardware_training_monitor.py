"""Read-only live reward dashboard from original RL journals.

No training, native launches, replay certification or changes to the evidence
tree. Partial episodes show step rewards but never a completed episode return.
Each series is one job, seed, objective and clock regime, never pooled across
different tasks/algorithms/reward functions. Output is derived diagnostics.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import html
from hashlib import sha256
import io
import json
from math import isfinite
import os
from pathlib import Path
import tempfile
import time

LEARNED = ("actor_critic", "reinforce", "ppo")
MACRO = "fpgai-research/rl-terminal-macro-training/v1"
PRUNE = {"episodes", "checkpoints", "training_state", "checkpoint",
         "fpgai_hls_project", "paper_campaign_journal", "preflight", "logs",
         "source_only", "inputs", "case", "physical", "reference"}


def _json(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular journal: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    if not path.exists():
        return []
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Unsafe journal: {path}")
    data = path.read_bytes()
    # Writer can be between write and newline. Ignore only the unfinished
    # last line, not invalid complete rows or gaps.
    return [json.loads(line) for line in data.splitlines(keepends=True)
            if line.endswith(b"\n")]


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def reward_description(mode, reference):
    if mode == "best_improvement":
        return "Qualified: ln(previous best latency / updated best latency) - 0.005; first qualified step: -0.005. Audited infeasible: -0.05."
    if mode in ("dense_latency", "dense_frequency") and _finite(reference) and reference > 0:
        objective = "qualified HLS latency (ns)" if mode == "dense_latency" else "qualified requested clock period (ns)"
        return f"Qualified: {reference:g} / ({reference:g} + {objective}) - 0.005. Audited infeasible: -0.05."
    return "Reward contract not recorded in this job metadata; showing recorded rewards only."


def _native_time(job, case):
    # The original path is absolute; do not follow links outside the job.
    if not isinstance(case, str):
        return None, None
    p = Path(case) / "vitis_invocation.json"
    if not p.is_absolute() or not p.resolve().is_relative_to(job.resolve()) or p.resolve() != p:
        return None, None
    if not p.is_file():
        return None, None
    try:
        v = _json(p)
        start = datetime.fromisoformat(v["started_utc"])
        duration = v["duration_seconds"]
        if start.tzinfo is None or not _finite(duration) or duration < 0:
            return None, None
        return start.timestamp(), float(duration)
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None, None


def _loss_fields(gradient):
    epochs = gradient.get("gradient_epochs", []) if isinstance(gradient, dict) else []
    last = epochs[-1] if epochs else {}
    names = ("loss", "actor_loss", "critic_loss", "entropy_loss",
             "supervised_feasibility_loss", "gradient_norm_before_clip",
             "ppo_clipped_fraction")
    return {k:last[k] if _finite(last.get(k)) else None for k in names}


def _step(job, row, ordinal, episode, step, best, reward):
    if not _finite(reward) or type(row.get("qualified")) is not bool:
        raise ValueError("Invalid recorded step reward/qualification")
    start, duration = _native_time(job, row.get("native_case"))
    return {"native_call":ordinal, "episode":episode+1, "step":step+1,
            "task_id":row["task_id"],"reward":float(reward),
            "qualified":row["qualified"],"best_qualified_latency_ns":best,
            "qualified_latency_ns":row.get("qualified_latency_ns"),
            "requested_clock_ns":row.get("requested_clock_ns"),
            "native_started_epoch_s":start,"vendor_seconds":duration}


def _episode(index, group, total, gradient):
    if not group or not _finite(total) or abs(sum(x["reward"] for x in group)-total)>1e-10:
        raise ValueError("Episode return does not match recorded step rewards")
    last = group[-1]
    return {"episode":index+1,"task_id":last["task_id"],
            "native_call":last["native_call"],"episode_return":float(total),
            "qualified_fraction":sum(x["qualified"] for x in group)/len(group),
            "best_qualified_latency_ns":last["best_qualified_latency_ns"],
            "optimizer_updates":gradient.get("total_optimizer_updates") if isinstance(gradient,dict) else None,
            "discounted_first_return":gradient.get("discounted_first_return") if isinstance(gradient,dict) else None,
            **_loss_fields(gradient)}


def read_job(job):
    job = Path(job).absolute()
    if job.resolve()!=job or not job.is_dir():
        raise ValueError("Unsafe training job directory")
    steps, episodes = [], []
    if (job/"campaign.json").is_file():
        meta = _json(job/"campaign.json")
        if meta.get("method") not in LEARNED or meta.get("evaluation") is not False or meta.get("split")!="train":
            raise ValueError("Not a trainable RL training job")
        budget = meta["original_vitis_calls_per_episode"]
        if type(budget) is not int or budget<1:
            raise ValueError("Invalid original episode budget")
        # Read committed episode boundaries first, then the step prefix.
        # The writer appends steps before committing the completed episode.
        committed = _jsonl(job/"episodes.jsonl")
        groups = {}
        for i,row in enumerate(_jsonl(job/"trials.jsonl")):
            ep, st = divmod(i,budget)
            if (row["episode"],row["step"])!=(ep,st):
                raise ValueError("Noncontiguous original training trials")
            value = _step(job,row,i+1,ep,st,row.get("best_qualified_latency_ns"),row["reward"])
            steps.append(value)
            groups.setdefault(ep,[]).append(value)
        for i,row in enumerate(committed):
            group = groups.get(i,[])
            if row["episode"]!=i or len(group)!=budget or row["native_calls"]!=budget or any(v["task_id"]!=row["task_id"] for v in group):
                raise ValueError("Incomplete or inconsistent completed episode")
            episodes.append(_episode(i,group,row["reward_sum"],row.get("gradient_receipt")))
        label = f"{meta['method']} | seed {meta['seed']} | {meta.get('clock_regime','unknown')}"
        total = meta["episodes"]
    else:
        meta = _json(job/"job.json")
        if meta.get("schema")!=MACRO:
            raise ValueError("Not a terminal-reward macro training job")
        j=meta["job"]; total=len(j["schedule"])
        label=f"macro PPO | seed {j['seed']} | {j.get('representation_variant','full')}"
        for i,task in enumerate(j["schedule"]):
            trial=job/f"episode_{i:06d}"/"trial.json"
            if not trial.exists():
                break
            row=_json(trial)
            if row["episode"]!=i or row["task_id"]!=task:
                raise ValueError("Noncontiguous macro episode")
            a=row["native_audit"]
            latency=a.get("hls_estimated_latency_ns")
            step=_step(job,{**row,"qualified":a["qualified"],"qualified_latency_ns":latency,
                            "requested_clock_ns":a.get("requested_clock_ns")},i+1,i,0,latency,row["reward"])
            steps.append(step)
            episodes.append(_episode(i,[step],row["reward"],row["gradient"]))
    cumulative=0.; time_known=True; first=steps[0]["native_started_epoch_s"] if steps else None
    for row in steps:
        duration=row["vendor_seconds"]; start=row["native_started_epoch_s"]
        if duration is None:
            time_known=False
        else:
            cumulative+=duration
        row["cumulative_vendor_seconds"]=cumulative if time_known else None
        row["elapsed_wall_seconds_at_native_end"]=(start-first+duration
            if start is not None and duration is not None and first is not None and start>=first else None)
    for i,row in enumerate(episodes):
        row["rolling_20_return"]=sum(x["episode_return"] for x in episodes[max(0,i-19):i+1])/min(i+1,20)
        row["cumulative_vendor_seconds"]=steps[row["native_call"]-1]["cumulative_vendor_seconds"]
        row["elapsed_wall_seconds_at_native_end"]=steps[row["native_call"]-1]["elapsed_wall_seconds_at_native_end"]
    return {"job":str(job),"label":label,"planned_episodes":total,
            "reward_mode":meta.get("reward_mode"),"reward_reference_ns":meta.get("reward_reference_ns"),
            "steps":steps,"episodes":episodes}


def discover(root):
    jobs=[]
    for folder,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d not in PRUNE and not d.startswith(("episode_","case_", "."))]
        p=Path(folder)
        try:
            if "campaign.json" in files:
                m=_json(p/"campaign.json")
                if m.get("method") in LEARNED and m.get("evaluation") is False and m.get("split")=="train":
                    journal=p/"trials.jsonl"
                    jobs.append((journal.stat().st_mtime_ns if journal.is_file() else (p/"campaign.json").stat().st_mtime_ns,p))
                dirs[:]=[]
            elif "job.json" in files:
                m=_json(p/"job.json")
                if m.get("schema")==MACRO:
                    trials=list(p.glob("episode_*/trial.json"))
                    latest=max((x.stat().st_mtime_ns for x in trials),default=(p/"job.json").stat().st_mtime_ns)
                    jobs.append((latest,p))
                dirs[:]=[]
        except (OSError,ValueError,TypeError):
            continue
    return [p for _,p in sorted(jobs,reverse=True)]


def _svg(series, *, x_label, title):
    # Each series is (label, [(x,y),...], color). Missing values remain gaps.
    pairs=[(x,y) for _,points,_ in series for x,y in points if _finite(x) and _finite(y)]
    if not pairs:
        return f"<h3>{html.escape(title)}</h3><p>No recorded points yet.</p>"
    xlo,xhi=min(x for x,y in pairs),max(x for x,y in pairs)
    ylo,yhi=min(y for x,y in pairs),max(y for x,y in pairs)
    if xhi==xlo:xhi=xlo+1
    if yhi==ylo:ylo-=.1;yhi+=.1
    margin=.06*(yhi-ylo);ylo-=margin;yhi+=margin
    sx=lambda x:64+790*(x-xlo)/(xhi-xlo)
    sy=lambda y:238-208*(y-ylo)/(yhi-ylo)
    parts=[f"<h3>{html.escape(title)}</h3><svg viewBox='0 0 890 282' role='img' aria-label='{html.escape(title)}'>"]
    for i in range(5):
        val=ylo+(yhi-ylo)*i/4; yy=sy(val)
        parts.append(f"<path d='M64 {yy:.2f}H854' stroke='#d5dce5'/><text x='58' y='{yy+4:.2f}' text-anchor='end'>{val:.4g}</text>")
        val=xlo+(xhi-xlo)*i/4; xx=sx(val)
        parts.append(f"<text x='{xx:.2f}' y='255' text-anchor='middle'>{val:.4g}</text>")
    parts.append(f"<text x='459' y='276' text-anchor='middle'>{html.escape(x_label)}</text>")
    for label,points,color in series:
        segment=[]
        def draw():
            if len(segment)==1:
                return f"<circle cx='{segment[0][0]:.2f}' cy='{segment[0][1]:.2f}' r='3' fill='{color}'/>"
            return f"<polyline points='{' '.join(f'{x:.2f},{y:.2f}' for x,y in segment)}' fill='none' stroke='{color}' stroke-width='1.8'/>"
        for x,y in points:
            if _finite(x) and _finite(y):segment.append((sx(x),sy(y)))
            elif segment:parts.append(draw());segment=[]
        if segment:parts.append(draw())
    parts.append("</svg><p>"+ " &nbsp; ".join(f"<span style='color:{color}'>● {html.escape(label)}</span>" for label,_,color in series)+"</p>")
    return "".join(parts)


def _job_slug(path):
    return sha256(str(path).encode()).hexdigest()[:20]


def render(data, jobs, refresh, *, history_prefix="jobs/"):
    esc=html.escape
    steps,episodes=data["steps"],data["episodes"]
    formula=reward_description(data["reward_mode"],data["reward_reference_ns"])
    point=lambda rows,x,y:[(r.get(x),r.get(y)) for r in rows]
    last=episodes[-1] if episodes else {}
    ret=last.get("episode_return")
    cards=f"<p><strong>{len(episodes)} / {data['planned_episodes']}</strong> completed episodes · <strong>{len(steps)}</strong> recorded native calls · last completed return: <strong>{ret if ret is not None else '—'}</strong></p>"
    plots=[
        _svg([("Step reward",point(steps,"native_call","reward"),"#2167a9")],x_label="Native compilation number",title="Reward at each audited native step"),
        _svg([("Episode return",point(episodes,"episode","episode_return"),"#2167a9"),("Rolling 20 episodes",point(episodes,"episode","rolling_20_return"),"#d56b18")],x_label="Completed episode",title="Undiscounted episode return"),
        _svg([("Episode return",point(episodes,"elapsed_wall_seconds_at_native_end","episode_return"),"#2167a9")],x_label="Elapsed seconds at native completion",title="Reward versus elapsed time (original invocation receipts)"),
        _svg([(k.replace("_"," "),point(episodes,"episode",k),color) for k,color in (("loss","#2167a9"),("actor_loss","#0b846e"),("critic_loss","#d56b18"),("supervised_feasibility_loss","#8e5ab4"))],x_label="Completed episode",title="Optimizer losses (last gradient epoch)"),
        _svg([("Qualified fraction",point(episodes,"episode","qualified_fraction"),"#0b846e")],x_label="Completed episode",title="Native qualification rate"),
        _svg([("Best latency in episode",point(episodes,"episode","best_qualified_latency_ns"),"#2167a9")],x_label="Completed episode",title="Best qualified HLS latency (ns; gaps are infeasible)"),
        _svg([("Requested clock",point(steps,"native_call","requested_clock_ns"),"#0b846e")],x_label="Native compilation number",title="Requested HLS clock period (ns)"),
    ]
    inventory="".join(f"<li><a href=\"{history_prefix}{_job_slug(p)}/index.html\">{esc(str(p))}</a></li>" for p in jobs)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta http-equiv="refresh" content="{refresh}"><title>FPGAI RL training monitor</title>
    <style>body{{font:16px system-ui;margin:32px auto;max-width:980px;padding:0 20px;color:#182334;background:#f8fafc}}section{{background:white;padding:18px;border:1px solid #d5dce5;border-radius:12px;margin:12px 0}}svg{{width:100%;font-size:11px}}code{{overflow-wrap:anywhere}}h1{{font-size:25px}}h3{{margin:8px 0}}li{{font-size:13px;overflow-wrap:anywhere}}</style>
    <h1>FPGAI · live episodic RL training</h1><p>Derived progress, not independent scientific audit. Training only; no mixed seeds, methods or objectives.</p>
    <section><h2>{esc(data['label'])}</h2><code>{esc(data['job'])}</code>{cards}<p><b>Reward:</b> {esc(str(data['reward_mode']))} — {esc(formula)}</p>
    <p>Incomplete episodes contribute step rewards only. Loss is not reward. HLS timing is not routed or board-measured performance.</p></section>
    {"".join("<section>"+p+"</section>" for p in plots)}
    <p><a href="steps.csv">Step CSV</a> · <a href="episodes.csv">Episode CSV</a></p>
    <details><summary>Discovered training jobs (latest first)</summary><ul>{inventory}</ul></details></html>"""


def _atomic(path, content):
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as f:
        temp=Path(f.name);f.write(content)
    try:os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()


def _csv(rows):
    out=io.StringIO()
    if rows:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    return out.getvalue()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--root",help="Automatically follow most recently active training job")
    source.add_argument("--job",help="Monitor one exact training job")
    p.add_argument("--output",required=True,help="Derived dashboard directory OUTSIDE original evidence")
    p.add_argument("--watch",type=int,default=0,help="Foreground refresh interval in seconds; Ctrl+C stops monitor only")
    a=p.parse_args(argv)
    root=Path(a.root or a.job).expanduser().resolve()
    out=Path(a.output).expanduser().resolve()
    evidence = next((p for p in (root,*root.parents) if (p/"setup.json").is_file()),root)
    if not root.is_dir() or out==evidence or out.is_relative_to(evidence) or evidence.is_relative_to(out) or a.watch<0 or (a.watch and a.watch<2):
        p.error("Require existing evidence, separate dashboard directory and refresh >=2 seconds")
    out.mkdir(parents=True,exist_ok=True)
    try:
        while True:
            jobs=[root] if a.job else discover(root)
            if jobs:
                # The root view follows the active job, while every discovered
                # job receives its own stable CSV and HTML paths. Completed
                # jobs need not be reread on every polling interval.
                for job in jobs:
                    dest=out/"jobs"/_job_slug(job)
                    if job!=jobs[0] and (dest/"index.html").is_file():
                        continue
                    try:
                        data=read_job(job)
                    except (OSError,ValueError,TypeError,KeyError) as error:
                        if not a.watch:raise
                        print(f"Journal not currently readable for {job}: {error}; retaining last snapshot",flush=True)
                        continue
                    dest.mkdir(parents=True,exist_ok=True)
                    _atomic(dest/"steps.csv",_csv(data["steps"]))
                    _atomic(dest/"episodes.csv",_csv(data["episodes"]))
                    _atomic(dest/"index.html",render(data,jobs,a.watch or 30,history_prefix="../"))
                    if job==jobs[0]:
                        _atomic(out/"steps.csv",_csv(data["steps"]))
                        _atomic(out/"episodes.csv",_csv(data["episodes"]))
                        _atomic(out/"index.html",render(data,jobs,a.watch or 30))
                        last=data["episodes"][-1] if data["episodes"] else {}
                        print(f"{data['label']} | episodes {len(data['episodes'])}/{data['planned_episodes']} | native calls {len(data['steps'])} | return {last.get('episode_return')} | {out/'index.html'}",flush=True)
            else:
                _atomic(out/"index.html",f"<meta http-equiv='refresh' content='{a.watch or 30}'><h1>No training journals yet</h1><p>{html.escape(str(root))}</p>")
                print("No training journals yet",flush=True)
            if not a.watch:break
            time.sleep(a.watch)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__=="__main__":
    raise SystemExit(main())
