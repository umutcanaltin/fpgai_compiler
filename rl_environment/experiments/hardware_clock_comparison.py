"""Compare two complete preregistered clock studies; never run vendor tools."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from .hardware_paper_setup import readiness
from .hardware_followup import _audited_full
from .hardware_campaign import _regular_file, _write_json_new
from .hardware_report import _csv
from ..evaluation.hardware_statistics import paired_budget_rows
from ..evaluation.hardware_clock_comparison import METHODS, clock_budget_summary


def compare_setup(root, output):
    root,output=Path(root).expanduser().absolute(),Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Clock comparison output is create-only")
    readiness(root,include_native_inventory=False)
    setup=json.loads(_regular_file(root/"setup.json").read_text())
    if not setup["registered_clock_comparison"]["enabled"]:
        raise ValueError("Both clock protocols must have been registered before native work")
    fixed,search=(json.loads(_regular_file(root/r/"full_plan.json").read_text())
                  for r in ("fixed","search"))
    if (fixed["source_revision_sha"]!=search["source_revision_sha"]
        or fixed["task_definitions"]!=search["task_definitions"]
        or fixed["registered_analysis"]!=search["registered_analysis"]
        or {k:v for k,v in fixed["options"].items() if k not in ("clock_regime","smoke_plan_file")}
           !={k:v for k,v in search["options"].items() if k not in ("clock_regime","smoke_plan_file")}
        or fixed["options"]["clock_regime"]!="fixed" or search["options"]["clock_regime"]!="search"):
        raise ValueError("Clock studies do not have matched preregistered protocols")
    _,fa,fjobs=_audited_full(fixed)
    _,sa,sjobs=_audited_full(search)
    if fa["tool_identity"]!=sa["tool_identity"]:
        raise ValueError("Clock studies use differing original Vitis tool identities")
    seeds=fixed["options"]["seeds"]
    tasks=fixed["registered_analysis"]["primary_test_task_ids"]
    from ..evaluation.hardware_latency_decomposition import decompose_pair,summarize_decomposition
    rows=[];decomposition=[]
    calls=None
    for method in METHODS:
        for seed in seeds:
            job=f"s{seed}_{method}_test"
            fp,sp=(next(j["plan"] for j in p["jobs"] if j["id"]==job) for p in (fixed,search))
            n=fp["original_vitis_calls_per_episode"]
            if sp["original_vitis_calls_per_episode"]!=n or fp["schedule"]!=sp["schedule"]:
                raise ValueError("Clock study schedules or budgets disagree")
            if calls is None:calls=n
            if calls!=n:raise ValueError("Different treatment budgets")
            a={t:[r for r in fjobs[job] if r["task_id"]==t] for t in tasks}
            b={t:[r for r in sjobs[job] if r["task_id"]==t] for t in tasks}
            for task in tasks:
                for budget in sorted({1,n}):
                    decomposition.append(decompose_pair(a[task],b[task],seed=seed,task_id=task,baseline=method+"_fixed",candidate=method+"_search",budget=budget,cohort="base"))
            for row in paired_budget_rows(a,b,seed=seed,split="test",baseline_label="fixed",
                                          candidate_label="search",calls=n):
                rows.append({"method":method,"seed":seed,"task_id":row["task_id"],
                             "budget":row["budget"],"fixed_best_ns":row["baseline_best_ns"],
                             "search_best_ns":row["candidate_best_ns"]})
    summaries,interactions=clock_budget_summary(rows,seeds=seeds,tasks=tasks,calls=calls)
    decomposition_summary=summarize_decomposition(decomposition,seeds=seeds,cohorts={"base":tasks})
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent,prefix=".clock-comparison-") as tmp:
        stage=Path(tmp)/"comparison";stage.mkdir()
        _csv(stage/"paired_clock_trials.csv",rows)
        _csv(stage/"clock_budget_summary.csv",summaries)
        _csv(stage/"learning_advantage_by_clock.csv",interactions)
        _csv(stage/"latency_decomposition_trials.csv",decomposition)
        _csv(stage/"latency_decomposition_summary.csv",decomposition_summary)
        result={"schema":"fpgai-research/rl-matched-clock-comparison/v1",
                "source_revision_sha":fixed["source_revision_sha"],
                "registered_clock_comparison":setup["registered_clock_comparison"],
                "source_setup_sha256":sha256(_regular_file(root/"setup.json").read_bytes()).hexdigest(),
                "fixed_plan_sha256":sha256(_regular_file(root/"fixed"/"full_plan.json").read_bytes()).hexdigest(),
                "search_plan_sha256":sha256(_regular_file(root/"search"/"full_plan.json").read_bytes()).hexdigest(),
                "both_full_studies_audited":True,"same_original_tool_identity":fa["tool_identity"],
                "final_budget":calls,"final_budget_summaries":[x for x in summaries if x["budget"]==calls],
                "final_budget_learning_advantage":[x for x in interactions if x["budget"]==calls],
                "native_calls_by_comparison":0,"independent_clock_cohorts_claimed":False,
                "secondary_latency_decomposition":decomposition_summary,
                "isolated_causal_clock_head_effect_claimed":False,"physical_speedup_claimed":False,
                "statistical_superiority_claimed":False}
        _write_json_new(stage/"summary.json",result)
        if output.exists() or output.is_symlink():raise FileExistsError("Clock comparison output appeared")
        stage.rename(output)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args(argv)
    try:
        print(json.dumps(compare_setup(a.root,a.output),indent=2,sort_keys=True,allow_nan=False))
        return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as e:
        print(f"Clock comparison stopped: {e}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
