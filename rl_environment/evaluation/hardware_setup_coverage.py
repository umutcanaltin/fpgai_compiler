"""Source-only prospective paper protocol coverage and maximum native budget."""


def validate_comprehensive(*, enabled, regimes, seeds, trained, transfer_target, external):
    if type(enabled) is not bool:
        raise ValueError("Explicit Boolean comprehensive protocol required")
    if not enabled:
        return
    if set(regimes)!={"fixed","search"} or len(regimes)!=2:
        raise ValueError("Comprehensive protocol requires both fixed and search clock studies")
    if len(set(seeds))<5:
        raise ValueError("Comprehensive protocol requires at least five registered seeds")
    if not trained:
        raise ValueError("Comprehensive protocol requires both original trained MNIST directories")
    if transfer_target is None:
        raise ValueError("Comprehensive protocol requires explicit distinct target device contract")
    if external is not True:
        raise ValueError("Comprehensive protocol requires original external hls4ml grid")


def coverage(registrations, *, trained, comprehensive):
    if not registrations or len({r["clock_regime"] for r in registrations})!=len(registrations):
        raise ValueError("Unique nonempty clock registrations required")
    counts={"main_smoke_hls":0,"main_full_hls":0,"reference_hls":0,
            "transfer_smoke_hls":0,"transfer_test_hls":0,
            "external_registered_max_hls":0,"external_source_ready_hls":0,
            "physical_vivado_max":0,"hybrid_vivado_max":0,"hybrid_smoke_vivado_max":0,"warm_start_hls":0,"warm_start_smoke_hls":0,"frequency_smoke_hls":0,"frequency_full_hls":0,
            "frequency_reference_hls":0,"frequency_vivado_max":0,"family_transfer_hls":0,"family_transfer_smoke_hls":0}
    transfer_regimes=[]
    external_regimes=[]
    frequency_regimes=[]
    blockers=[]
    for row in registrations:
        for field,key in (("smoke_calls","main_smoke_hls"),("full_calls","main_full_hls"),
                          ("separate_reference_native_calls","reference_hls"),
                          ("separate_max_vivado_calls","physical_vivado_max")):
            value=row[field]
            if type(value) is not int or value<0:raise ValueError("Invalid registered budget: "+field)
            counts[key]+=value
        for field,key in (("separate_warm_start_hls_calls","warm_start_hls"),("separate_warm_start_smoke_hls_calls","warm_start_smoke_hls")):
            warm=row.get(field,0)
            if type(warm) is not int or warm<0:raise ValueError("Invalid warm-start HLS budget")
            counts[key]+=warm
        for field,key in (("separate_hybrid_vivado_calls","hybrid_vivado_max"),("separate_hybrid_smoke_vivado_calls","hybrid_smoke_vivado_max")):
            value=row.get(field,0)
            if type(value) is not int or value<0:raise ValueError("Invalid hybrid physical budget")
            counts[key]+=value
        for field,key in (("separate_family_transfer_hls_calls","family_transfer_hls"),("separate_family_transfer_smoke_hls_calls","family_transfer_smoke_hls")):
            value=row.get(field,0)
            if type(value) is not int or value<0:raise ValueError("Invalid family-transfer budget")
            counts[key]+=value
        supplements=row["supplemental_studies"]
        regime=row["clock_regime"]
        if "device_transfer" in supplements:
            transfer_regimes.append(regime)
            transfer=supplements["device_transfer"]
            for field,key in (("target_smoke_calls","transfer_smoke_hls"),("target_evaluation_calls","transfer_test_hls")):
                value=transfer[field]
                if type(value) is not int or value<0:raise ValueError("Invalid transfer budget")
                counts[key]+=value
        if "frequency" in supplements:
            frequency_regimes.append(regime)
            for field,key in (("frequency_smoke_calls","frequency_smoke_hls"),("frequency_full_calls","frequency_full_hls"),
                              ("frequency_reference_hls_calls","frequency_reference_hls"),("frequency_max_vivado_calls","frequency_vivado_max")):
                value=supplements["frequency"][field]
                if type(value) is not int or value<0:raise ValueError("Invalid frequency budget")
                counts[key]+=value
        if "external_hls4ml" in supplements:
            external_regimes.append(regime)
            external=supplements["external_hls4ml"]
            total,ready=external["max_native_calls"],external["prepared_native_calls"]
            if type(total) is not int or type(ready) is not int or not 0<=ready<=total:
                raise ValueError("Invalid external slot counts")
            counts["external_registered_max_hls"]+=total
            counts["external_source_ready_hls"]+=ready
            if ready!=total:
                blockers.append({"regime":regime,"study":"external_hls4ml",
                                 "unavailable_source_slots":total-ready,
                                 "reason":"Missing distinct source-ready external slots; full matched cohort not currently possible"})
    both={r["clock_regime"] for r in registrations}=={"fixed","search"}
    all_transfer=set(transfer_regimes)=={"fixed","search"}
    fixed_external=external_regimes==["fixed"]
    frequency_registered=frequency_regimes==["search"]
    all_registered=bool(both and trained and all_transfer and fixed_external and frequency_registered)
    if comprehensive and not all_registered:
        raise ValueError("Comprehensive setup omitted a required study")
    maximum=sum(counts[k] for k in ("main_smoke_hls","main_full_hls","reference_hls",
                                    "transfer_smoke_hls","transfer_test_hls","external_registered_max_hls",
                                    "frequency_smoke_hls","frequency_full_hls","frequency_reference_hls","warm_start_hls","warm_start_smoke_hls","family_transfer_hls","family_transfer_smoke_hls"))
    return {"comprehensive_requested":comprehensive,"all_comprehensive_studies_registered":all_registered,
            "both_clock_regimes":both,"trained_application_models_registered":bool(trained),
            "device_transfer_regimes":sorted(transfer_regimes),"external_grid_regimes":external_regimes,
            "frequency_study_registered":frequency_registered,
            "family_transfer_registered":counts["family_transfer_hls"]>0 and counts["family_transfer_smoke_hls"]>0,
            "budgets":counts,"maximum_registered_hls_calls":maximum,
            "external_source_ready_budget_upper_bound":maximum-counts["external_registered_max_hls"]+counts["external_source_ready_hls"],
            "separate_max_vivado_calls":counts["physical_vivado_max"]+counts["frequency_vivado_max"]+counts["hybrid_vivado_max"]+counts["hybrid_smoke_vivado_max"],
            "source_coverage_blockers":blockers,
            "comprehensive_source_registration_without_known_coverage_blockers":all_registered and not blockers,
            "native_qualification_proven":False,"training_authorized":False}
