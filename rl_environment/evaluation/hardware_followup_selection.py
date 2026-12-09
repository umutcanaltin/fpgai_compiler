"""Outcome-independent follow-up cohorts and feasible HLS case selection."""
from math import isfinite
from .hardware_physical_outcomes import FAILED_ATTEMPT
from ..clock_actions import CLOCK_MIN_NS, CLOCK_MAX_NS, normalize_clock_period_ns

# Fixed before any native result; relative to the selected HLS design only.
ROUTED_PERIOD_FACTORS = (0.8, 0.9, 1.0, 1.1, 1.25)


def routed_periods(original_period_ns):
    """Unique bounded 10 ps candidates; no monotonic routing assumption."""
    if (type(original_period_ns) not in (int, float)
            or normalize_clock_period_ns(original_period_ns, decimals=2) != original_period_ns):
        raise ValueError("Invalid original selected HLS clock")
    return sorted({normalize_clock_period_ns(
        min(CLOCK_MAX_NS, max(CLOCK_MIN_NS, original_period_ns * factor)), decimals=2)
        for factor in ROUTED_PERIOD_FACTORS})


def summarize_routed_clock_sweep(rows, observations):
    """Report fastest observed strictly qualified candidate, never extrapolate Fmax."""
    by_id = {r['id']: r for r in observations}
    if (len(by_id) != len(observations) or len({r['id'] for r in rows}) != len(rows)
            or set(by_id) != {r['id'] for r in rows}):
        raise ValueError("Physical sweep observations differ from registered cases")
    groups = {}
    for row in rows:
        groups.setdefault((row['task_id'], row['method']), []).append(row)
    results = []
    for (task, method), group in sorted(groups.items()):
        passed = []
        pending = 0
        failed_attempts = 0
        for row in group:
            obs = by_id[row['id']]
            strict = obs['strict_clean_DRC_E4']
            if type(strict) is not bool:
                raise ValueError("Invalid physical qualification flag")
            if strict:
                if (not row['prepared'] or obs['status'] != 'STRICT_CLEAN_DRC_OOC_E4'
                        or obs['requested_clock_ns'] != row['clock_ns']
                        or obs['validated_routed_requested_frequency_mhz'] != 1000. / row['clock_ns']):
                    raise ValueError("Qualified routed clock differs from registered period")
                passed.append(row)
            elif obs['status'] == FAILED_ATTEMPT and row['prepared']:
                failed_attempts += 1
            elif obs['status'] != 'ROUTED_OBSERVATION_NOT_STRICT_E4' and row['prepared']:
                pending += 1
        best = min(passed, key=lambda x: x['clock_ns']) if passed else None
        original = group[0].get('original_hls_requested_clock_ns')
        results.append({'task_id': task, 'method': method,
            'original_hls_requested_clock_ns': original,
            'registered_periods_ns': sorted(r['clock_ns'] for r in group if 'clock_ns' in r),
            'prepared_count': sum(r['prepared'] for r in group),
            'strict_qualified_count': len(passed), 'pending_or_unaudited_count': pending,
            'audited_failed_attempt_count_no_E4':failed_attempts,
            'all_registered_candidates_audited': all(r['prepared'] for r in group) and pending == 0,
            'all_registered_candidates_have_routed_observations':all(r['prepared'] for r in group) and pending == 0 and failed_attempts == 0,
            'fastest_observed_strict_period_ns': best['clock_ns'] if best else None,
            'fastest_observed_strict_frequency_mhz': 1000. / best['clock_ns'] if best else None,
            'fastest_observed_case_id': best['id'] if best else None,
            'routed_global_maximum_proven': False})
    return results


def followup_contract(tasks, *, seeds, families, strata, application_tasks, profile, reward_mode="dense_latency"):
    cells={}
    for task in sorted(tasks,key=lambda t:t.id):
        if task.split=="test" and task.id not in application_tasks:
            cells.setdefault((families[task.id],strata[task.id]),task.id)
    ids=[cells[k] for k in sorted(cells)] if profile=="full" else []
    frequency = reward_mode == "dense_frequency"
    return {"enabled_for_full_profile":profile=="full",
            "reference_task_ids":sorted(t.id for t in tasks if t.split=="test") if profile=="full" else [],
            "reference_calls_per_task":1,"reference_excluded_from_learning_budget":True,
            "physical_task_ids":ids,"physical_seed":min(seeds),
            "physical_methods":["random","untrained_gnn","ppo"],
            "physical_selection":("minimum_qualified_requested_clock_then_latency_then_earliest_trial"
                                  if reward_mode=="dense_frequency" else "minimum_qualified_hls_estimated_latency_then_earliest_trial"),
            "missing_qualified_case":"retain_missing_no_replacement",
            "physical_max_vivado_calls":3*len(ids)*(len(ROUTED_PERIOD_FACTORS) if frequency else 1),
            "native_physical_calls_in_main_budget":False,
            "physical_clock":("bounded_relative_sweep_of_identical_selected_rtl" if frequency else "original_selected_case_requested_clock"),
            "physical_period_factors":list(ROUTED_PERIOD_FACTORS) if frequency else [1.0],
            "physical_mode":"out_of_context_no_board_deployment"}


def select_trial(rows, *, frequency=False):
    if not rows:
        raise ValueError("Missing complete original task episode")
    for row in rows:
        if type(row["qualified"]) is not bool:
            raise ValueError("Invalid trial qualification")
        latency=row["qualified_latency_ns"]
        if row["qualified"]:
            if type(latency) not in (int,float) or not isfinite(latency) or latency<=0:
                raise ValueError("Invalid qualified latency")
        elif latency is not None:
            raise ValueError("Infeasible trial has qualified latency")
    feasible=[r for r in rows if r["qualified"]]
    if frequency:
        for r in feasible:
            period=r["requested_clock_ns"]
            if type(period) not in (int,float) or not isfinite(period) or period<=0:
                raise ValueError("Missing qualified original requested period")
        return min(feasible,key=lambda r:(r["requested_clock_ns"],r["qualified_latency_ns"],r["step"])) if feasible else None
    return min(feasible,key=lambda r:(r["qualified_latency_ns"],r["step"])) if feasible else None
