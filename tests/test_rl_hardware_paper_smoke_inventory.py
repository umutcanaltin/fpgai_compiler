"""Original smoke inventory layout fixtures, no compiler or vendor launches."""
import json
import pytest
from rl_environment.experiments.hardware_paper_capacity import smoke_measurements


def test_separate_native_smoke_groups_and_routed_ready_subset(tmp_path):
    def write(path,obj):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(obj))
    def call(root,duration):
        write(root/"vitis_invocation.json",{"duration_seconds":duration})
    main=tmp_path/"main"/"job"
    call(main/"case_a",2.0);call(main/"case_b",4.0)
    warm=tmp_path/"warm"
    call(warm/"macro"/"episode_000000"/"case",5.0)
    call(warm/"eval"/"task"/"case_0000",6.0)
    family=tmp_path/"family"
    call(family/"train"/"episode_000000"/"case",7.0)
    call(family/"eval"/"task"/"case_0000",8.0)
    plan=tmp_path/"smoke_plan.json"
    write(plan,{"jobs":[{"root":str(main)}],
        "registered_warm_start":{"macro_training_jobs":[{"id":"macro"}],"jobs":[{"id":"eval"}]},
        "registered_family_transfer":{"training_jobs":[{"id":"train"}],"evaluation_jobs":[{"id":"eval"}]}})
    physical=tmp_path/"physical_study"
    write(physical/"followup.json",{"physical_cases":[{"id":"a","prepared":True},{"id":"b","prepared":False}]})
    write(physical/"physical"/"a"/"vivado"/"vivado_invocation.json",{"duration_seconds":9.0})
    def stage(ident,h,v,args):
        return {"id":ident,"block":"smoke","max_hls_calls":h,"max_vivado_calls":v,"argv":args}
    common=["--plan-file",str(plan)]
    stages=[stage("search.smoke",2,0,common),
            stage("search.warm.smoke.train",1,0,common+["--root",str(warm)]),
            stage("search.warm.smoke.evaluate",1,0,common+["--root",str(warm)]),
            stage("search.family.smoke.train",1,0,common+["--root",str(family)]),
            stage("search.family.smoke.evaluate",1,0,common+["--root",str(family)]),
            stage("search.hybrid_physical.smoke.route",0,2,["--root",str(physical)])]
    done=[s["id"] for s in stages];schedule={"stages":stages}
    rows=smoke_measurements(tmp_path,schedule,done)
    assert {k:[d for _,d in v] for k,v in rows.items()}==dict(zip(done,[[2.,4.],[5.],[6.],[7.],[8.],[9.]]))
    assert all(n>0 for cohort in rows.values() for n,_ in cohort)
    call(main/"unexpected",1.)
    with pytest.raises(ValueError,match="inventory differs"):smoke_measurements(tmp_path,schedule,done)
