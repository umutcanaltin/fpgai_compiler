"""Pure local execution DAG: all native budgets registered, no launches."""
from pathlib import Path
import re

SCHEMA="fpgai-research/rl-local-execution-manifest/v1"
CALLS="@AUTHORIZED_CALLS@"
CASE="@ORIGINAL_CASE_ID@"


def build_execution_manifest(root,setup,plans,*,transfers=None,externals=None):
    """Inputs are already source-revalidated, pinned registrations and plans."""
    root=Path(root);transfers=transfers or {};externals=externals or {}
    stages=[]
    def add(ident,requires,module,args,*,hls=0,vivado=0,mode="read_only",ids=None,reason=None):
        if mode not in ("read_only","phase","case","unavailable") or min(hls,vivado)<0 or hls and vivado:
            raise ValueError("Invalid execution stage")
        if any(type(n) is not int for n in (hls,vivado)):raise ValueError("Invalid native budget")
        row={"id":ident,"requires":list(requires),"mode":mode,"max_hls_calls":hls,"max_vivado_calls":vivado,
             "argv":["-m","rl_environment.experiments."+module,*map(str,args)] if module else None,
             "native_launches_authorized":False}
        if ids is not None:row["registered_case_ids"]=list(ids)
        if reason is not None:row["reason"]=reason
        stages.append(row)
        return ident

    def phase(ident,requires,module,args,budget):
        return add(ident,requires,module,[*args,"--authorize-calls",CALLS],hls=budget,mode="phase")

    def main_study(prefix,folder,smoke,full,*,frequency=False,dependency=()):
        smfile=folder/"smoke_plan.json";file=folder/"full_plan.json"
        sm=phase(prefix+".smoke",dependency,"hardware_experiment",["--plan-file",smfile,"--run-smoke"],smoke["total_native_call_budget"])
        prev=sm
        for split in ("train","validation","test"):
            prev=phase(prefix+"."+split,[prev],"hardware_experiment",["--plan-file",file,"--run-phase",split],full["native_calls_by_split"][split])
        final=prev
        follow=folder/"followup_native"
        args=["--plan-file",file,"--root",follow]
        prep=add(prefix+".followup.prepare",[final],"hardware_followup",[*args,"--prepare"])
        reg=full["registered_followup"]
        reference=add(prefix+".followup.reference",[prep],"hardware_followup",[*args,"--run-reference-task",CASE,"--authorize-calls",CALLS],
            hls=len(reg["reference_task_ids"]),mode="case",ids=reg["reference_task_ids"])
        physical=add(prefix+".followup.physical",[prep],"hardware_followup",[*args,"--run-physical-case",CASE,"--authorize-calls",CALLS],
            vivado=reg["physical_max_vivado_calls"],mode="case",reason="Use prepared original case IDs from followup.json; never substitute missing designs")
        add(prefix+".followup.audit",[reference,physical],"hardware_followup",[*args,"--audit"])
        if not frequency:
            add(prefix+".publication",[final],"hardware_publication",["--plan-file",file,"--output",folder/"publication"])
        return sm,final

    def paired_study(prefix,folder,smoke,full,main_sm,main_final,key,module,roots):
        sr,fr=folder/roots[0],folder/roots[1]
        a=smoke[key];b=full[key]
        if not b["enabled"]:return None
        if not a["enabled"]:raise ValueError("Full supplemental study lacks registered smoke")
        train_key="macro_training_native_calls" if key=="registered_warm_start" else "training_native_calls"
        smargs=["--plan-file",folder/"smoke_plan.json","--root",sr]
        fargs=["--plan-file",folder/"full_plan.json","--root",fr,"--smoke-root",sr]
        st=phase(prefix+".smoke.train",[main_sm],module,[*smargs,"--run-phase","train"],a[train_key])
        se=phase(prefix+".smoke.evaluate",[st],module,[*smargs,"--run-phase","evaluate"],a["evaluation_native_calls"])
        ft=phase(prefix+".full.train",[se,main_final],module,[*fargs,"--run-phase","train"],b[train_key])
        fe=phase(prefix+".full.evaluate",[ft],module,[*fargs,"--run-phase","evaluate"],b["evaluation_native_calls"])
        return se,fe,sr,fr

    mains={}
    for registration in setup["registrations"]:
        name=registration["clock_regime"];folder=root/name
        smoke,full=plans[name]["smoke"],plans[name]["full"]
        sm,final=main_study(name,folder,smoke,full)
        mains[name]=final
        warm=paired_study(name+".warm",folder,smoke,full,sm,final,"registered_warm_start",
            "hardware_warm_start",("warm_smoke_native","warm_full_native"))
        if warm:
            se,fe,sr,fr=warm
            add(name+".warm.capacity",[se],"hardware_warm_start",["--plan-file",folder/"full_plan.json","--root",fr,"--smoke-root",sr,"--capacity"])
            add(name+".warm.report",[fe],"hardware_warm_start",["--plan-file",folder/"full_plan.json","--root",fr,"--smoke-root",sr,"--report",folder/"warm_report"])
            sp,fp=folder/"hybrid_physical_smoke",folder/"hybrid_physical_full"
            for kind,plan,source,physical,prereq in (("smoke",smoke,sr,sp,[se]),("full",full,fr,fp,[fe,name+".hybrid_physical.smoke.audit"])):
                key=name+".hybrid_physical."+kind
                args=["--plan-file",folder/(kind+"_plan.json"),"--warm-root",source,"--root",physical]
                if kind=="full":args+=["--smoke-warm-root",sr]
                prepared=add(key+".prepare",prereq,"hardware_hybrid_physical",[*args,"--prepare"])
                if kind=="full":args+=["--smoke-physical-root",sp]
                native=add(key+".route",[prepared],"hardware_hybrid_physical",[*args,"--run-case",CASE,"--authorize-calls",CALLS],
                    vivado=plan["registered_hybrid_physical"]["max_vivado_calls"],mode="case",reason="Select only source-ready case IDs from original followup.json")
                add(key+".audit",[native],"hardware_hybrid_physical",[*args,"--audit"])
            add(name+".hybrid_physical.capacity",[name+".hybrid_physical.smoke.audit"],"hardware_hybrid_physical",
                ["--plan-file",folder/"full_plan.json","--warm-root",fr,"--root",fp,"--smoke-warm-root",sr,"--smoke-physical-root",sp,"--capacity"])
        family=paired_study(name+".family",folder,smoke,full,sm,final,"registered_family_transfer",
            "hardware_family_transfer",("family_smoke_native","family_full_native"))
        if family:
            se,fe,sr,fr=family
            add(name+".family.report",[fe,name+".warm.full.evaluate"],"hardware_family_transfer",
                ["--plan-file",folder/"full_plan.json","--root",fr,"--smoke-root",sr,"--warm-root",folder/"warm_full_native","--report",folder/"family_report"])
        supplements=registration["supplemental_studies"]
        if "frequency" in supplements:
            f=folder/"frequency";fs,ff=plans[name]["frequency_smoke"],plans[name]["frequency_full"]
            _,fend=main_study(name+".frequency",f,fs,ff,frequency=True)
            add(name+".frequency.report",[fend,final],"hardware_frequency",["--root",f,"--report",f/"report"])
        if "device_transfer" in supplements:
            f=folder/"device_transfer";t=transfers[name]
            tsm=phase(name+".transfer.smoke",[sm],"hardware_experiment",["--plan-file",f/"target_smoke_plan.json","--run-smoke"],t["target_smoke_calls"])
            jobs=[]
            for j in t["jobs"]:
                jobs.append(phase(name+".transfer."+j["id"],[tsm,final],"hardware_device_transfer",
                    ["--root",f,"--run-job",j["id"]],j["plan"]["planned_max_original_vitis_calls"]))
            add(name+".transfer.report",jobs,"hardware_device_transfer",["--root",f,"--report",f/"report"])
        if "external_hls4ml" in supplements:
            f=folder/"external_hls4ml";e=externals[name]
            jobs=[]
            for row in e["cases"]:
                ident=name+".external."+row["case_id"]
                if row["prepared"]:
                    jobs.append(add(ident,[final],"hardware_external",["--root",f,"--run-case",row["case_id"],"--authorize-calls",CALLS],hls=1,mode="phase"))
                else:
                    jobs.append(add(ident,[final],None,[],hls=1,mode="unavailable",reason=row["status"]))
            add(name+".external.report",jobs,"hardware_external",["--root",f,"--report",f/"report"])
    if set(mains)=={"fixed","search"}:
        add("clock_comparison",[mains["fixed"],mains["search"]],"hardware_clock_comparison",["--root",root,"--output",root/"clock_comparison"])
    return validate_manifest(stages,setup["protocol_coverage"])


def validate_manifest(stages,coverage):
    ids=set()
    for stage in stages:
        ident=stage["id"]
        if ident in ids or not set(stage["requires"])<=ids:
            raise ValueError("Duplicate stage or forward/missing dependency: "+ident)
        ids.add(ident)
    hls=sum(s["max_hls_calls"] for s in stages);vivado=sum(s["max_vivado_calls"] for s in stages)
    if hls!=coverage["maximum_registered_hls_calls"] or vivado!=coverage["separate_max_vivado_calls"]:
        raise ValueError("Execution manifest does not reconcile with registered tool budgets")
    return {"schema":SCHEMA,"stages":stages,"maximum_registered_hls_calls":hls,
            "maximum_registered_vivado_calls":vivado,
            "unavailable_source_stages":[s["id"] for s in stages if s["mode"]=="unavailable"],
            "dependency_order_is_advisory_underlying_commands_audit_evidence":True,
            "native_launches_authorized":False,"no_automatic_retry":True}


def stage_argv(stage,*,authorize=None,case=None):
    """Resolve ONE explicitly selected stage. Downstream runners re-audit."""
    mode=stage["mode"]
    if mode=="unavailable" or stage["argv"] is None:raise ValueError("Source stage unavailable")
    budget=stage["max_hls_calls"]+stage["max_vivado_calls"]
    if mode=="read_only":
        if authorize is not None or case is not None:raise ValueError("Read-only stage accepts no native authorization")
    elif mode=="case":
        from .hardware_case_batch import authorized_case_ids
        ids=authorized_case_ids([case] if isinstance(case,str) else case,authorize,maximum=budget,registered=stage.get("registered_case_ids"))
        # Every registered dynamic-case flag supports repeatable IDs.
        argv=stage["argv"];idx=argv.index(CASE)
        if idx<1 or not argv[idx-1].startswith("--"):raise ValueError("Missing registered case flag")
        flag=argv[idx-1]
        return [*argv[:idx-1],*(arg for ident in ids for arg in (flag,ident)),
                *[str(authorize) if a==CALLS else a for a in argv[idx+1:]]]
    elif mode=="phase":
        if case is not None or type(authorize) is not int or not 0<=authorize<=budget:
            raise ValueError("Explicit native authorization within registered maximum required")
    else:raise ValueError("Unknown stage mode")
    return [str(authorize) if a==CALLS else case if a==CASE else a for a in stage["argv"]]
