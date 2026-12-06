"""Create publication plots/tables from a fresh independent complete audit.

No figure can be generated from an incomplete full cohort. No figure uses
invented latency or unqualified resource counts. Matplotlib is optional
until the publication stage. Native Vitis/Vivado calls: zero.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .hardware_report import report, _csv
from .hardware_campaign import _regular_file, _write_json_new
from ..evaluation.hardware_statistics import PRIMARY_CONTRASTS, summarize_budget


def _read_csv(path):
    with _regular_file(path).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def primary_curves(saved, rows):
    """Compute each primary budget curve on the registered base cohort only."""
    registered=saved["registered_analysis"]["primary_test_task_ids"]
    seeds=saved["options"]["seeds"]
    limit=max(j["plan"]["original_vitis_calls_per_episode"] for j in saved["jobs"] if j["plan"]["split"]=="test")
    groups={}
    for raw in rows:
        contrast=(raw["baseline"],raw["candidate"])
        if raw["split"]!="test" or raw["task_id"] not in registered or contrast not in PRIMARY_CONTRASTS:
            continue
        row=dict(raw,seed=int(raw["seed"]),budget=int(raw["budget"]))
        for key in ("baseline_best_ns","candidate_best_ns"):
            row[key]=None if raw[key] in ("",None) else float(raw[key])
        groups.setdefault((*contrast,row["budget"]),[]).append(row)
    out=[]
    for baseline,candidate in PRIMARY_CONTRASTS:
        for budget in range(1,limit+1):
            stats=summarize_budget(groups.get((baseline,candidate,budget),[]),
                                  expected_seeds=seeds,expected_tasks=registered,request_intervals=False)
            if stats is None:
                raise ValueError("Incomplete registered primary publication cohort")
            out.append({"baseline":baseline,"candidate":candidate,"budget":budget,**stats})
    return out


def _plot_series(plt,root,stem,groups,*,xkey,ykey,xlabel,ylabel,reference=None,ylim=None):
    fig,ax=plt.subplots(figsize=(6.0,3.8),layout="constrained")
    try:
        for label,rows in groups:
            # NaN gaps retain undefined conditional statistics.
            points=sorted(rows,key=lambda x:x[xkey])
            ax.plot([x[xkey] for x in points],
                    [float("nan") if x[ykey] is None else x[ykey] for x in points],
                    marker="o",markersize=3,label=label)
        if reference is not None:
            ax.axhline(reference,linestyle="--",linewidth=.9,color="0.5")
        if ylim is not None: ax.set_ylim(*ylim)
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.grid(axis="y",alpha=.22)
        ax.legend(frameon=False,fontsize=9)
        for ext in ("svg","pdf"):
            fig.savefig(root/f"{stem}.{ext}",bbox_inches="tight")
    finally:
        plt.close(fig)


def create_publication(saved,output):
    if saved.get("options",{}).get("reward_mode")=="dense_frequency":
        raise ValueError("Frequency study requires its registered frequency report, not latency-primary figures")
    if saved.get("options",{}).get("profile")!="full":
        raise ValueError("Publication figures require the complete preregistered full profile")
    output=Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Publication output is create-only")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent,prefix=".rl-publication-") as tmp:
        stage=Path(tmp)/"bundle"
        stage.mkdir()
        evidence=stage/"audited_report"
        summary=report(saved,evidence)
        if not summary["complete_experiment"] or any(x["status"]!="COMPLETE_MATCHED_COHORT" for x in summary["primary_test_endpoints"]):
            raise ValueError("Publication refused: incomplete or unaudited study")
        primary=primary_curves(saved,_read_csv(evidence/"paired_budget_trials.csv"))
        _csv(stage/"primary_base_budget_curves.csv",primary)
        endpoints=summary["primary_test_endpoints"]
        _csv(stage/"primary_endpoints.csv",endpoints)
        groups=[(f"PPO vs {a}",[x for x in primary if x["baseline"]==a])
                for a,b in PRIMARY_CONTRASTS]
        for name,key,label,ref,lim in (
            ("test_win_score","candidate_win_score","Feasibility-first paired win score",.5,(0,1)),
            ("test_feasibility_difference","feasibility_difference","PPO minus baseline feasible fraction",0.,(-1,1)),
            ("test_conditional_latency_ratio","conditional_geometric_candidate_over_baseline_ratio","PPO / baseline latency (both feasible)",1.,None)):
            _plot_series(plt,stage,name,groups,xkey="budget",ykey=key,
                         xlabel="Original HLS calls per held-out graph",ylabel=label,reference=ref,ylim=lim)
        lc=summary["validation_learning_curve"]
        if saved["registered_learning_curve"]["enabled"]:
            if not lc or any(x["status"]!="COMPLETE_MATCHED_COHORT" for x in lc):
                raise ValueError("Incomplete preregistered validation checkpoint cohort")
            _plot_series(plt,stage,"validation_learning_curve",[("PPO vs untrained GNN",lc)],
                         xkey="training_native_calls_per_seed_at_checkpoint",ykey="candidate_win_score",
                         xlabel="Completed original training HLS calls per seed",
                         ylabel="Validation paired win score",reference=.5,ylim=(0,1))
        costs=_read_csv(evidence/"native_costs_by_treatment.csv")
        if not costs or any(x["complete"]!="True" for x in costs):
            raise ValueError("Incomplete original treatment cost rows")
        treatments=sorted({x["treatment"] for x in costs})
        fig,ax=plt.subplots(figsize=(8,5.6),layout="constrained")
        try:
            bottom=[0]*len(treatments)
            for split in ("training","validation","test"):
                counts=[sum(int(r[f"audited_{split}_calls"]) for r in costs if r["treatment"]==name) for name in treatments]
                ax.barh(treatments,counts,left=bottom,label=split.title())
                bottom=[a+b for a,b in zip(bottom,counts)]
            ax.set_xlabel("Original HLS calls across registered seeds")
            ax.legend(frameon=False)
            for ext in ("svg","pdf"):
                fig.savefig(stage/f"native_costs.{ext}",bbox_inches="tight")
        finally: plt.close(fig)
        files={str(p.relative_to(stage)):sha256(p.read_bytes()).hexdigest() for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest={"schema":"fpgai-research/rl-publication-bundle/v1","source_revision_sha":saved["source_revision_sha"],
                  "clock_regime":saved["options"]["clock_regime"],"complete_audited_experiment":True,
                  "native_calls_by_exporter":0,"physical_measurements":False,
                  "primary_scope":"registered_base_test_tasks_only",
                  "conditional_latency_requires_both_feasible":True,
                  "statistical_superiority_claimed":False,"matplotlib_version":matplotlib.__version__,
                  "files_sha256":files}
        _write_json_new(stage/"publication_manifest.json",manifest)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Publication output appeared during export")
        stage.rename(output)
    return manifest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan-file",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args(argv)
    try:
        plan=json.loads(_regular_file(Path(args.plan_file)).read_text())
        result=create_publication(plan,args.output)
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
        return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,ImportError) as exc:
        print(f"Paper publication stopped: {type(exc).__name__}: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
