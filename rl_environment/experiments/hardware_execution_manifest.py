"""Inspect or run one registered local paper stage. No implicit native execution."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from .hardware_paper_setup import readiness
from .hardware_campaign import _regular_file
from ..evaluation.hardware_execution_manifest import build_execution_manifest,stage_argv


def _json(path):
    return json.loads(_regular_file(Path(path)).read_text())


def manifest(root,*,include_inventory=False):
    root=Path(root).expanduser().absolute()
    checked=readiness(root,include_native_inventory=include_inventory)
    setup=_json(root/"setup.json")
    if checked["protocol_coverage"]!=setup["protocol_coverage"]:
        raise ValueError("Revalidated setup differs")
    plans={};transfers={};externals={}
    for registration in setup["registrations"]:
        name=registration["clock_regime"];folder=root/name
        plans[name]={"smoke":_json(registration["smoke_plan"]),"full":_json(registration["full_plan"])}
        supplements=registration["supplemental_studies"]
        if "frequency" in supplements:
            for kind in ("smoke","full"):plans[name]["frequency_"+kind]=_json(folder/"frequency"/(kind+"_plan.json"))
        if "device_transfer" in supplements:transfers[name]=_json(folder/"device_transfer"/"transfer.json")
        if "external_hls4ml" in supplements:externals[name]=_json(folder/"external_hls4ml"/"external.json")
    result=build_execution_manifest(root,setup,plans,transfers=transfers,externals=externals)
    doc={**result,"source_revision_sha":setup["source_revision_sha"],"setup_root":str(root),
            "source_registration_verified":True,"native_readiness_not_proven":True}
    if include_inventory:doc["current_readiness_inventory"]=checked
    return doc


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True)
    modes=parser.add_mutually_exclusive_group();modes.add_argument("--run-stage");modes.add_argument("--status",action="store_true",help="Include current phase inventories and smoke-based capacity")
    parser.add_argument("--authorize-calls",type=int);parser.add_argument("--case-id",action="append")
    a=parser.parse_args(argv)
    try:
        doc=manifest(a.root,include_inventory=a.status)
        if not a.run_stage:
            if a.authorize_calls is not None or a.case_id is not None:raise ValueError("Manifest is read-only")
            print(json.dumps(doc,indent=2,sort_keys=True,allow_nan=False));return 0
        row=next((s for s in doc["stages"] if s["id"]==a.run_stage),None)
        if row is None:raise ValueError("Unknown registered stage")
        command=stage_argv(row,authorize=a.authorize_calls,case=a.case_id)
        # Foreground, same interpreter and environment, no shell evaluation.
        return subprocess.run([sys.executable,*command],check=False).returncode
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as e:
        print(f"Local execution manifest stopped: {e}",file=sys.stderr);return 2

if __name__=="__main__":raise SystemExit(main())
