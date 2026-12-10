"""Pure whole-paper capacity fixtures; no native tools."""
import pytest
from rl_environment.evaluation.hardware_paper_capacity import project_paper,smoke_proxy

def fixture():
    def row(ident,block,h=0,v=0,mode="phase"):
        return dict(id=ident,block=block,max_hls_calls=h,max_vivado_calls=v,mode=mode)
    stages=[row("fixed.smoke","smoke",h=2),row("search.hybrid_physical.smoke.route","smoke",v=1),
            row("search.family.smoke.train","smoke",h=1),row("fixed.train","full",h=10),
            row("fixed.external.a","full",h=1,mode="unavailable"),row("fixed.followup.physical","full",v=2),
            row("search.family.full.train","full",h=3)]
    completed=[s["id"] for s in stages if s["block"]=="smoke"]
    measurements={"fixed.smoke":[(100,2),(200,4)],"search.hybrid_physical.smoke.route":[(1000,10)],
                  "search.family.smoke.train":[(300,5)]}
    return {"stages":stages},completed,measurements

def test_full_capacity_combines_tools_and_preserves_unavailable():
    doc,done,m=fixture()
    out=project_paper(doc,done,m,free_bytes=1024**3+7350)
    assert out["complete_capacity_estimate"]
    assert out["combined_case_storage_floor_bytes"]==1024**3+7350
    assert out["known_floor_fits_current_free_storage"]
    assert out["by_tool"]["vitis_hls"]["projected_calls"]==13
    assert out["by_tool"]["vitis_hls"]["projected_serial_vendor_seconds"]==45
    assert out["by_tool"]["vivado"]["projected_serial_vendor_seconds"]==20
    assert out["source_unavailable_slots_not_projected"][0]["stage"]=="fixed.external.a"
    assert next(r for r in out["stage_estimates"] if r["tool"]=="vivado")["proxy_not_same_study"]

def test_missing_smoke_measurement_and_remaining_budget():
    doc,done,m=fixture();m.pop("search.family.smoke.train")
    out=project_paper(doc,done,m,free_bytes=0)
    assert not out["complete_capacity_estimate"] and not out["known_floor_fits_current_free_storage"]
    assert out["unprojected_stages"][0]["stage"]=="search.family.full.train"
    out=project_paper(doc,done+["search.family.full.train"],m,free_bytes=0)
    assert out["complete_capacity_estimate"]
    with pytest.raises(ValueError):project_paper(doc,done[:-1],m,free_bytes=0)
    m["fixed.smoke"]=[(100,float("nan"))]
    with pytest.raises(ValueError):project_paper(doc,done,m,free_bytes=0)


def test_physical_proxy_prefers_same_regime_and_labels_cross_regime():
    doc,done,m=fixture()
    fixed=dict(id="fixed.hybrid_physical.smoke.route",block="smoke",max_hls_calls=0,max_vivado_calls=1,mode="case")
    full=dict(id="fixed.hybrid_physical.full.route",block="full",max_hls_calls=0,max_vivado_calls=2,mode="case")
    doc["stages"].extend([fixed,full]);done.append(fixed["id"])
    m[fixed["id"]]=[(50,2)]
    out=project_paper(doc,done,m,free_bytes=10**12)
    rows={r["stage"]:r for r in out["stage_estimates"]}
    assert rows[full["id"]]["smoke_stage"]==fixed["id"]
    assert not rows[full["id"]]["proxy_not_same_study"]
    assert rows["fixed.followup.physical"]["proxy_not_same_study"]
    m.pop(fixed["id"])
    out=project_paper(doc,done,m,free_bytes=10**12)
    rows={r["stage"]:r for r in out["stage_estimates"]}
    assert rows[full["id"]]["proxy_not_same_study"]
