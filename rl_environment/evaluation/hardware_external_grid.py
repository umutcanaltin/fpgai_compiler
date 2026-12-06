"""Prospectively fixed original hls4ml search grid and censored budget matching.

The grid is our baseline using the real external compiler, not a recreation
of another paper's optimizer. A source-incompatible/duplicate/unaudited
slot never becomes a native infeasible measurement or a matched budget.
"""
from math import isfinite, isclose

QUALIFIED = "QUALIFIED_MATCHED_EXTERNAL_HLS_ESTIMATE"
INFEASIBLE = "AUDITED_MATCHED_EXTERNAL_INFEASIBLE"
GRID = tuple((bits, 6, reuse) for bits in (16, 12) for reuse in (1, 2, 4, 8, 16))


def grid_contract(calls, *, grid):
    if type(grid) is not bool or type(calls) is not int or calls < 1:
        raise ValueError("Typed search mode and positive native budget required")
    if grid and calls != len(GRID):
        raise ValueError("Registered grid must match the full per-task source budget exactly")
    points = GRID if grid else GRID[:1]
    return [{"slot": i, "precision_bits": b, "integer_bits": k, "reuse_factor": rf}
            for i, (b, k, rf) in enumerate(points)]


def case_id(task_id, slot, grid):
    return f"{task_id}__slot_{slot:02d}" if grid else task_id


def comparable(row):
    """Only complete matched native reports can count as a budget slot."""
    latency = row["qualified_latency_ns"]
    if row["status"] == QUALIFIED:
        if row.get("qualified") is not True or type(latency) not in (int,float) or not isfinite(latency) or latency <= 0:
            raise ValueError("Qualified external result lacks valid latency")
        return True
    if row.get("qualified") is not False or latency is not None:
        raise ValueError("Nonqualified external result cannot have qualified latency")
    return row["status"] == INFEASIBLE


def budget_rows(external, source_trials, *, seed, task_id, calls):
    """Emit every budget, preserving observed but unmatched prefixes."""
    if type(calls) is not int or calls < 1 or len(external) != calls or len(source_trials) < calls:
        raise ValueError("Missing or extra registered budget slots")
    if [r["slot"] for r in external] != list(range(calls)):
        raise ValueError("External slots must be exact and ordered")
    best_a = best_b = None
    complete = True
    rows = []
    observed = 0
    for i, (a,b) in enumerate(zip(external,source_trials[:calls]),1):
        if b["step"] != i-1 or b["task_id"] != task_id:
            raise ValueError("Original source episode order differs")
        good = comparable(a)
        complete = complete and good
        observed += int(good)
        if a["qualified"]:
            value = a["qualified_latency_ns"]
            best_a = value if best_a is None else min(best_a,value)
        value = b["qualified_latency_ns"]
        if type(b["qualified"]) is not bool:
            raise ValueError("Invalid source qualification")
        if b["qualified"]:
            if type(value) not in (int,float) or not isfinite(value) or value <= 0:
                raise ValueError("Invalid qualified source latency")
            best_b = value if best_b is None else min(best_b,value)
        elif value is not None:
            raise ValueError("Infeasible source latency must remain null")
        if best_b != b["best_qualified_latency_ns"]:
            raise ValueError("Source best-so-far mismatch")
        score = None
        if complete:
            if best_a is None: score = .5 if best_b is None else 1.
            elif best_b is None: score = 0.
            else: score = .5 if isclose(best_a,best_b,rel_tol=1e-12,abs_tol=0.) else float(best_b<best_a)
        rows.append({"task_id":task_id,"seed":seed,"budget":i,
                     "external_slot_status":a["status"],
                     "matched_external_native_slots":observed,
                     "matched_native_prefix":complete,
                     "external_best_observed_ns":best_a,
                     "ppo_best_ns":best_b,
                     "ppo_win_score":score,
                     "conditional_ppo_over_external_latency_ratio":
                        best_b/best_a if complete and best_a is not None and best_b is not None else None})
    return rows
