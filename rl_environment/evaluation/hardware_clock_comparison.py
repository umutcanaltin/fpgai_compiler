"""Secondary paired clock-regime analysis, not independent samples or QoR prediction."""
from math import isfinite
from .hardware_statistics import summarize_budget

METHODS = ("random", "untrained_gnn", "ppo")


def clock_comparison_contract(regimes):
    return {"enabled": set(regimes) == {"fixed", "search"},
            "methods": list(METHODS), "split": "test",
            "scope": "registered_base_tasks_only",
            "paired_seeds_and_tasks": True,
            "all_native_budgets_matched": True,
            "both_full_studies_required": True,
            "intervals_or_significance_claims": False,
            "training_and_search_regimes_change_together": True,
            "secondary_latency_decomposition":{"budgets":"first_and_final","conditional_on_both_qualified":True,
                "same_best_latency_selection":True,"descriptive_not_causal":True,"native_calls":0}}


def clock_budget_summary(rows, *, seeds, tasks, calls):
    """Require one matched best-so-far row per method/seed/task/budget.

    Positive advantage interaction means the PPO-vs-random win score
    increased in the learned-clock protocol. It does NOT isolate a causal
    clock-head effect, because training and evaluation regimes both change.
    """
    if type(calls) is not int or calls < 1:
        raise ValueError("Positive matched native budget required")
    if not seeds or not tasks or len(set(seeds)) != len(seeds) or len(set(tasks)) != len(tasks):
        raise ValueError("Unique nonempty registered seed/task cohort required")
    expected = {(m,s,t,b) for m in METHODS for s in seeds for t in tasks
                for b in range(1,calls+1)}
    by_key = {}
    for row in rows:
        key = (row["method"],row["seed"],row["task_id"],row["budget"])
        if key in by_key or key not in expected:
            raise ValueError("Duplicate or unexpected matched clock evidence")
        for field in ("fixed_best_ns","search_best_ns"):
            v = row[field]
            if v is not None and (type(v) not in (int,float) or not isfinite(v) or v <= 0):
                raise ValueError("Invalid qualified latency")
        by_key[key] = row
    if set(by_key) != expected:
        raise ValueError("Incomplete registered matched clock cohort")
    def score(a,b):
        if a is None:
            return .5 if b is None else 1.
        if b is None:
            return 0.
        # Keep the same near-equality rule as primary endpoint.
        if abs(a-b) <= 1e-12*abs(b):
            return .5
        return float(b<a)
    summaries, interactions = [], []
    for budget in range(1,calls+1):
        for method in METHODS:
            matched = []
            for s in seeds:
                for t in tasks:
                    item=by_key[method,s,t,budget]
                    matched.append({"seed":s,"task_id":t,"split":"test","budget":budget,
                                    "baseline":"fixed","candidate":"search",
                                    "baseline_best_ns":item["fixed_best_ns"],
                                    "candidate_best_ns":item["search_best_ns"]})
            stats=summarize_budget(matched,expected_seeds=seeds,expected_tasks=tasks,request_intervals=False)
            summaries.append({"method":method,"budget":budget,**stats})
        for control in ("random","untrained_gnn"):
            fixed_scores,search_scores=[],[]
            for s in seeds:
                for t in tasks:
                    a,b=by_key[control,s,t,budget],by_key["ppo",s,t,budget]
                    fixed_scores.append(score(a["fixed_best_ns"],b["fixed_best_ns"]))
                    search_scores.append(score(a["search_best_ns"],b["search_best_ns"]))
            fixed=sum(fixed_scores)/len(fixed_scores)
            search=sum(search_scores)/len(search_scores)
            interactions.append({"control":control,"candidate":"ppo","budget":budget,
                                 "paired_cells":len(fixed_scores),
                                 "fixed_protocol_win_score":fixed,
                                 "search_protocol_win_score":search,
                                 "search_minus_fixed_win_score":search-fixed,
                                 "statistical_superiority_claimed":False})
    return summaries,interactions
