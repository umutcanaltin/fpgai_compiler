"""Paper-wide conservative projection from completed smoke-stage measurements.

Pure aggregation: never launches a tool and never treats estimates as results.
"""
from math import isfinite

def smoke_proxy(stage):
    """Map each registered full native stage to a prospective smoke cohort."""
    ident=stage["id"];parts=ident.split(".");regime=parts[0]
    if stage["max_vivado_calls"]:
        return "search.hybrid_physical.smoke.route",("hybrid_physical" not in parts)
    if "warm" in parts or "family" in parts:
        return ident.replace(".full.",".smoke."),False
    if "frequency" in parts:return regime+".frequency.smoke","followup" in parts
    if "transfer" in parts:return regime+".transfer.smoke",False
    return regime+".smoke",("external" in parts or "followup" in parts)


def project_paper(schedule,completed,measurements,*,free_bytes):
    if type(free_bytes) is not int or free_bytes<0:raise ValueError("Invalid available storage")
    stages=schedule["stages"];smoke={s["id"]:s for s in stages if s["block"]=="smoke"}
    if not set(smoke)<=set(completed):raise ValueError("Complete original smoke block first")
    rows=[];missing=[];unavailable=[]
    for s in stages:
        ident=s["id"];h=s["max_hls_calls"];v=s["max_vivado_calls"]
        if s["block"]!="full" or ident in completed or not (h or v):continue
        if s["mode"]=="unavailable":
            unavailable.append({"stage":ident,"registered_hls_calls":h,"registered_vivado_calls":v})
            continue
        source,proxy=smoke_proxy(s)
        # Prefer the same regime's actual physical smoke when registered.
        # Fixed-only runs may have no search smoke; never invent a projection.
        if v:
            own=ident.split(".")[0]+".hybrid_physical.smoke.route"
            if own in smoke and measurements.get(own):
                source,proxy=own,"hybrid_physical" not in ident.split(".")
            elif source in smoke and measurements.get(source):
                proxy=proxy or source.split(".")[0]!=ident.split(".")[0]
        if source not in smoke or source not in measurements or not measurements[source]:
            missing.append({"stage":ident,"smoke_stage":source,"hls_calls":h,"vivado_calls":v})
            continue
        cohort=measurements[source]
        for size,duration in cohort:
            if type(size) is not int or size<=0 or type(duration) not in (int,float) or not isfinite(duration) or duration<0:
                raise ValueError("Invalid original smoke measurement")
        n=h+v;sizes=[p[0] for p in cohort];seconds=[p[1] for p in cohort]
        rows.append({"stage":ident,"smoke_stage":source,"proxy_not_same_study":proxy,
                     "tool":"vivado" if v else "vitis_hls","registered_remaining_upper_bound":n,
                     "smoke_cases":len(cohort),"largest_smoke_case_bytes":max(sizes),
                     "projected_bytes_at_smoke_mean":sum(sizes)/len(sizes)*n,
                     "projected_serial_vendor_seconds":sum(seconds)/len(seconds)*n,
                     "case_storage_floor_bytes":(3*max(sizes)*n+1)//2})
    floor=sum(r["case_storage_floor_bytes"] for r in rows)+(1024**3 if rows else 0)
    by_tool={tool:{"projected_calls":sum(r["registered_remaining_upper_bound"] for r in rows if r["tool"]==tool),
                   "projected_serial_vendor_seconds":sum(r["projected_serial_vendor_seconds"] for r in rows if r["tool"]==tool),
                   "projected_bytes_at_smoke_mean":sum(r["projected_bytes_at_smoke_mean"] for r in rows if r["tool"]==tool)}
             for tool in ("vitis_hls","vivado")}
    return {"schema":"fpgai-research/rl-paper-capacity/v1","stage_estimates":rows,"unprojected_stages":missing,
            "source_unavailable_slots_not_projected":unavailable,"by_tool":by_tool,"free_bytes":free_bytes,
            "combined_case_storage_floor_bytes":floor,"known_floor_fits_current_free_storage":free_bytes>=floor,
            "complete_capacity_estimate":not missing,"native_calls_by_projection":0,
            "uses_registered_remaining_upper_bounds_not_actual_calls":True,
            "excludes_python_audits_report_storage_and_other_overhead":True,
            "not_a_runtime_or_storage_guarantee":True,"assumes_serial_vendor_execution":True}
