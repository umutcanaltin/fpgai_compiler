"""Paper-wide scheduling and coverage contracts; no native execution."""

from .hardware_physical_outcomes import AUDITED_ATTEMPT_STATUSES, FAILED_ATTEMPT as PHYSICAL_FAILED_ATTEMPT

SCHEMA="fpgai-research/rl-paper-campaign/v1"


def campaign_schedule(manifest):
    """Stable topological partition: every smoke/capacity stage before full."""
    stages=manifest["stages"]
    by_id={s["id"]:s for s in stages}
    if len(by_id)!=len(stages):raise ValueError("Duplicate campaign stage")
    smoke=set()
    for s in stages:
        ident=s["id"];parts=ident.split(".")
        if "smoke" in parts or parts[-1]=="capacity":smoke.add(ident)
    # A smoke block must not depend on full work.
    for ident in smoke:
        if not set(by_id[ident]["requires"])<=smoke:raise ValueError("Smoke stage depends on full work: "+ident)
    done=set();order=[]
    for block,ids in (("smoke",smoke),("full",set(by_id)-smoke)):
        for s in stages:
            if s["id"] not in ids:continue
            if not set(s["requires"])<=done:raise ValueError("Invalid campaign dependency order")
            order.append({**s,"block":block});done.add(s["id"])
    budgets={b:{tool:sum(s["max_"+tool+"_calls"] for s in order if s["block"]==b)
                for tool in ("hls","vivado")} for b in ("smoke","full")}
    if any(sum(v[t] for v in budgets.values())!=manifest["maximum_registered_"+t+"_calls"] for t in ("hls","vivado")):
        raise ValueError("Paper block budgets differ from manifest")
    return {"schema":SCHEMA,"stages":order,"block_maxima":budgets,
            "smoke_barrier_before_full":True,"native_launches_authorized":False}


def remaining_block_maxima(schedule,completed):
    stages=schedule["stages"]
    if not set(completed)<={s["id"] for s in stages}:raise ValueError("Unknown completed stage")
    return {b:{t:sum(s["max_"+t+"_calls"] for s in stages if s["block"]==b and s["id"] not in completed)
               for t in ("hls","vivado")} for b in ("smoke","full")}


def admit_all(schedule,completed,*,hls_max,vivado_max):
    """Authorize the exact total remaining ceiling, before any smoke launch."""
    maxima=remaining_block_maxima(schedule,completed)
    for tool,auth in (("hls",hls_max),("vivado",vivado_max)):
        expected=sum(v[tool] for v in maxima.values())
        if type(auth) is not int or auth!=expected:
            raise ValueError(f"Exact remaining whole-paper {tool} upper-bound authorization required: {expected}")
    return maxima


def admit_block(schedule,block,completed,*,hls_max,vivado_max):
    """Exact authorization of remaining registered upper bounds, not actual calls."""
    stages=schedule["stages"];ids={s["id"] for s in stages}
    if block not in ("smoke","full") or not set(completed)<=ids:raise ValueError("Unknown block or stage receipt")
    if block=="full" and any(s["block"]=="smoke" and s["id"] not in completed for s in stages):
        raise ValueError("Complete original smoke block first")
    pending=[s for s in stages if s["block"]==block and s["id"] not in completed]
    for tool,auth in (("hls",hls_max),("vivado",vivado_max)):
        expected=sum(s["max_"+tool+"_calls"] for s in pending)
        if type(auth) is not int or auth!=expected:
            raise ValueError(f"Exact remaining registered {tool} upper-bound authorization required: {expected}")
    return pending


def next_stage(schedule,completed):
    """Only the first pending registered stage; never skip or reorder work."""
    stages=schedule["stages"]
    ids={s["id"] for s in stages}
    done=set(completed)
    if len(ids)!=len(stages) or not done<=ids:
        raise ValueError("Invalid completed stage inventory")
    # Completed work must be a prefix for the journaled staged runner.
    pending=[s for s in stages if s["id"] not in done]
    if pending and any(s["id"] in done for s in stages[stages.index(pending[0]):]):
        raise ValueError("Journal is not a registered stage prefix")
    if not pending:return None
    stage=pending[0]
    if not set(stage["requires"])<=done:
        raise ValueError("Next stage lacks registered prerequisites")
    if stage["block"]=="full" and any(s["block"]=="smoke" and s["id"] not in done for s in stages):
        raise ValueError("Complete original smoke block first")
    return stage


def admit_next(schedule,completed,*,ident,hls_max,vivado_max):
    stage=next_stage(schedule,completed)
    if stage is None:raise ValueError("All registered stages already completed")
    if ident!=stage["id"]:
        raise ValueError("Explicit next registered stage required: "+stage["id"])
    for tool,auth in (("hls",hls_max),("vivado",vivado_max)):
        expected=stage["max_"+tool+"_calls"]
        if type(auth) is not int or auth!=expected:
            raise ValueError(f"Exact next-stage {tool} upper-bound authorization required: {expected}")
    return stage


def validate_case_result(stage,result,ids):
    """Match the exact original admitted case cohort, including negatives."""
    if stage["mode"]!="case":raise ValueError("Expected case stage")
    if len(set(ids))!=len(ids):raise ValueError("Duplicate original admitted cases")
    if not ids:
        if result.get("status")!="NO_PREPARED_CASES_NO_NATIVE_CALL":raise ValueError("Missing no-case receipt")
        return
    reference=stage["id"].endswith(".reference")
    field="completed_reference_cases" if reference else "completed_cases"
    rows=result.get(field,[result])
    key="task_id" if reference else "id"
    statuses={"AUDITED_REFERENCE"} if reference else AUDITED_ATTEMPT_STATUSES
    if (not isinstance(rows,list) or len(rows)!=len(ids) or {r[key] for r in rows}!=set(ids)
            or any(r["status"] not in statuses for r in rows)):
        raise ValueError("Original admitted case cohort incomplete or unaudited")


def check_stage_result(stage,result):
    """Return coverage restrictions; fail incomplete prepared physical cohorts."""
    if not isinstance(result,dict):raise ValueError("Expected typed stage result")
    ident=stage["id"];parts=ident.split(".");limitations=[]
    if stage["mode"]=="unavailable":
        if result.get("status")!="UNAVAILABLE_REGISTERED_SLOT":raise ValueError("Invalid unavailable receipt")
        return ["registered_source_slot_unavailable"]
    argv=stage.get("argv") or []
    if stage["mode"]=="phase":
        if "--run-smoke" in argv and result.get("status")!="AUDITED_SMOKE_ACCEPTED":raise ValueError("Original smoke did not audit complete")
        if "--run-phase" in argv and result.get("status")!="AUDITED_PHASE_COMPLETE":raise ValueError("Original phase did not audit complete")
        if "transfer" in parts and "--run-job" in argv and result.get("audit",{}).get("status")!="AUDITED_COMPLETE":raise ValueError("Original transfer job did not audit complete")
        if "external" in parts and "--run-case" in argv:
            from .hardware_external_outcomes import validate_external_result, FAILED_ATTEMPT as EXTERNAL_FAILED_ATTEMPT, INCOMPARABLE
            status=validate_external_result(result,case_id=argv[argv.index("--run-case")+1])
            if status==EXTERNAL_FAILED_ATTEMPT:limitations.append("audited_external_process_failed_not_design_infeasibility")
            if status==INCOMPARABLE:limitations.append("audited_external_observation_incomparable")
    if parts[-1]=="capacity":
        p=result["projection"]
        if p["combined_floor_fits_current_free_storage"] is not True:raise ValueError("Smoke-derived storage capacity insufficient")
    if parts[-1]=="audit" and ("followup" in parts or "hybrid_physical" in parts):
        physical=result["physical"]
        accepted=AUDITED_ATTEMPT_STATUSES
        unavailable={"NO_QUALIFIED_HLS_CASE_NO_REPLACEMENT","ORIGINAL_RTL_UNAVAILABLE_NO_REPLACEMENT"}
        if any(r["status"] not in accepted|unavailable for r in physical):
            raise ValueError("Prepared physical cohort incomplete or unaudited")
        if any(r["status"] not in accepted for r in physical):limitations.append("some_registered_physical_selections_unavailable")
        if any(r["status"]==PHYSICAL_FAILED_ATTEMPT for r in physical):limitations.append("some_audited_vivado_attempts_failed_no_E4_not_design_infeasibility")
        if "smoke" in parts and not any(r["strict_clean_DRC_E4"] is True for r in physical):
            raise ValueError("Physical smoke lacks a strict internally timing-qualified route")
        if "smoke" not in parts and not any(r["strict_clean_DRC_E4"] is True for r in physical):
            limitations.append("no_strict_qualified_physical_route")
        if any(r["status"]!="AUDITED_REFERENCE" for r in result.get("reference",[])):
            raise ValueError("Original reference cohort incomplete")
    if parts[-1]=="publication" and result.get("complete_audited_experiment") is not True:
        raise ValueError("Incomplete publication cohort")
    if parts[-1]=="report":
        if "warm" in parts and result.get("complete_matched_cohort") is not True:raise ValueError("Incomplete warm cohort")
        if "family" in parts and result.get("status")!="AUDITED_COMPLETE":raise ValueError("Incomplete family cohort")
        if "frequency" in parts and result.get("both_full_studies_audited") is not True:raise ValueError("Incomplete frequency cohort")
        if "transfer" in parts and result.get("complete_audited_target_cohort") is not True:raise ValueError("Incomplete device transfer cohort")
        if "external" in parts:
            counts=result["external_attempt_coverage"]
            if counts["all_prepared_attempts_audited"] is not True or counts["audited_prepared_attempts"]!=counts["prepared_slots"]:
                raise ValueError("Incomplete external prepared attempt cohort")
            if counts["failed_process_attempts"]:limitations.append("some_external_process_attempts_failed_not_design_infeasibility")
            if result.get("matched_full_budget_comparison_available") is not True:
                limitations.append("external_full_matched_comparison_unavailable")
    if ident=="clock_comparison" and result.get("both_full_studies_audited") is not True:
        raise ValueError("Incomplete fixed/search comparison")
    return limitations


def paper_questions(schedule,coverage):
    """Prospective claims and precise evidence sources, not conclusions."""
    ids={s["id"] for s in schedule["stages"]}
    def row(ident,question,stages,scope,*,registered=True):
        present=[s for s in stages if s in ids]
        return {"id":ident,"question":question,"result_stages":present,
                "registration_complete":bool(registered and len(present)==len(stages)),
                "interpretation_limit":scope}
    return [
        row("RQ1","Does learned joint architecture/clock selection improve qualified latency over matched controls?",
            ["search.publication"],"Primary base-graph paired results; both-feasible latency ratio and feasibility separately."),
        row("RQ2","How many original synthesis evaluations does a learned initialization save?",
            ["search.warm.report"],"Equal budgets and longer cold reference, not a global optimum; include training amortization and frozen supervised QoR diagnostics."),
        row("RQ3","Which representation and clock decisions contribute to performance?",
            ["search.publication","search.warm.report","clock_comparison"],"Matched ablations; fixed/search cohorts share graphs, not independent samples."),
        row("RQ4","Does learning transfer to unseen graph structures, broad operator families and another device?",
            ["search.publication","search.family.report","search.transfer.report","fixed.transfer.report"],
            "Family results descriptive; target device uses same backend, no cross-vendor claim."),
        row("RQ5","Can a frequency-focused policy find faster qualified requested clocks?",
            ["search.frequency.report","search.frequency.followup.audit"],"HLS clock and routed internal clock distinguished; no proof of global Fmax."),
        row("RQ6","Do the selected low-latency architectures retain timing feasibility after routing?",
            ["search.hybrid_physical.full.audit","search.followup.audit","fixed.followup.audit"],
            "Out-of-context routed timing only; cycles times period is an estimate, not board latency."),
        row("RQ7","How does the approach behave on original trained neural networks?",
            ["search.warm.report","search.hybrid_physical.full.audit"],
            "Separate trained application cohort; sample conformance, not classification accuracy or board energy.",
            registered=coverage["trained_application_models_registered"]),
        row("RQ8","How does the method compare with an external hls4ml design grid?",
            ["fixed.external.report"],"Only complete matched native prefix comparisons; grid is not reproduction of an external search algorithm."),
    ]
