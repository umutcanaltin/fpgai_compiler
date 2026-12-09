"""Original native receipt inventory fixtures; no vendor launch."""
import json
import pytest
from rl_environment.experiments.hardware_paper_native_ledger import native_ledger


def fixture(root):
    def write(path,obj):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))
    def call(path,tool,seconds,success=True):
        write(path,dict(tool=tool,duration_seconds=seconds,completed_successfully=success,
                        timed_out=False,returncode=0 if success else 1))
    main=root/"main"/"job";call(main/"case_a"/"vitis_invocation.json","vitis_hls",2.)
    warm=root/"warm";call(warm/"macro"/"episode_000000"/"case"/"vitis_invocation.json","vitis_hls",3.)
    family=root/"family";call(family/"eval"/"task"/"case_0000"/"vitis_invocation.json","vitis_hls",4.)
    follow=root/"follow";call(follow/"physical"/"a"/"vivado"/"vivado_invocation.json","vivado",5.,False)
    external=root/"external";call(external/"a"/"native.json","vitis_hls",6.)
    plan=root/"plan.json"
    write(plan,{"jobs":[{"root":str(main),"plan":{"split":"train","planned_max_original_vitis_calls":1}}],
        "registered_warm_start":{"macro_training_jobs":[{"id":"macro","native_calls":1}]},
        "registered_family_transfer":{"evaluation_jobs":[{"id":"eval","native_calls":1}]}})
    def stage(id,h,v,mode,args):
        return dict(id=id,block="full",max_hls_calls=h,max_vivado_calls=v,mode=mode,argv=args)
    common=["--plan-file",str(plan)]
    stages=[stage("search.train",1,0,"phase",common+["--run-phase","train"]),
            stage("search.warm.full.train",1,0,"phase",common+["--root",str(warm),"--run-phase","train"]),
            stage("search.family.full.evaluate",1,0,"phase",common+["--root",str(family),"--run-phase","evaluate"]),
            stage("search.followup.physical",0,2,"case",["--root",str(follow),"--run-physical-case","@ID@"]),
            stage("fixed.external.a",1,0,"phase",["--root",str(external),"--run-case","a"]),
            stage("fixed.external.b",1,0,"unavailable",None)]
    complete={s["id"]:dict(authorized_hls_calls=0 if s["mode"]=="unavailable" else s["max_hls_calls"],
                             authorized_vivado_calls=1 if s["max_vivado_calls"] else 0,argv=s["argv"]) for s in stages}
    complete["search.followup.physical"]["argv"]=["--root",str(follow),"--run-physical-case","a","--authorize-calls","1"]
    return {"stages":stages},complete,main


def test_receipt_counts_and_vendor_time_not_authorization_ceiling(tmp_path):
    schedule,complete,_=fixture(tmp_path)
    rows,stages,summary=native_ledger(tmp_path,schedule,complete)
    assert len(rows)==5 and len(stages)==6
    assert summary["by_tool"]=={"vitis_hls":{"receipt_backed_calls":4,"recorded_vendor_seconds":15.},
                               "vivado":{"receipt_backed_calls":1,"recorded_vendor_seconds":5.}}
    route=next(r for r in stages if r["stage"]=="search.followup.physical")
    assert route["registered_vivado_max"]==2 and route["receipt_backed_vivado_calls"]==1
    assert route["failed_or_unsuccessful_processes"]==1


def test_missing_or_duplicate_receipt_refused(tmp_path):
    schedule,complete,main=fixture(tmp_path)
    p=main/"case_a"/"vitis_invocation.json";original=p.read_text();p.unlink()
    with pytest.raises(ValueError,match="count differs"):native_ledger(tmp_path,schedule,complete)
    p.write_text(original)
    duplicate={**schedule["stages"][0],"id":"search.train_duplicate"}
    schedule["stages"].append(duplicate);complete[duplicate["id"]]=complete["search.train"]
    with pytest.raises(ValueError,match="multiple stages"):native_ledger(tmp_path,schedule,complete)
