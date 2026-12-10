"""Validate prospective source evidence without compiler or native execution."""
import re
from hashlib import sha256

SOURCE_POOL_SIZE=8


def source_pool_seed(seed,task_id):
    return int.from_bytes(sha256(f"{seed}:{task_id}:source_pool".encode()).digest()[:8],"big")

VARIANTS=("full","no_message_passing","no_contract_features")


def _digest(value):
    return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{64}",value) is not None


def _zero(value):
    return type(value) is int and value==0


def _termination(summary,depth,*,sampled):
    edits=summary["accepted_architecture_edits"];stops=summary["accepted_stop_actions"]
    draws=summary["recorded_source_draws"];kind=summary["termination"]
    if (any(type(x) is not int for x in (edits,stops,draws)) or not 0<=edits<=depth
            or not 0<=stops<=1 or draws<edits+stops or summary["max_architecture_edits"]!=depth
            or not _zero(summary["native_calls_before_termination"])):
        raise ValueError("Invalid source termination counts")
    expected="policy_stop" if stops and edits<depth else "depth_cap" if not stops and edits==depth else "source_menu_exhausted" if not stops else None
    if kind!=expected or (sampled and kind=="source_menu_exhausted"):
        raise ValueError("Inconsistent original source termination")


def validate_preflight(preflight,plan):
    """Check all per-task source witnesses against the original registration.

    This validates receipt consistency, not a replay of compiler execution.
    The setup pins receipt bytes and source/runtime independently.
    """
    definitions={t["id"]:t for t in plan["task_definitions"]}
    rows=preflight["tasks"]
    if (preflight.get("status")!="SOURCE_PREFLIGHT_PASSED_NOT_NATIVE_QUALIFIED"
            or not _zero(preflight.get("native_vitis_calls"))
            or len(rows)!=len(definitions) or {r["task_id"] for r in rows}!=set(definitions)):
        raise ValueError("Incomplete original setup source-preflight receipt")
    n=plan["jobs"][0]["plan"]["original_vitis_calls_per_episode"]
    enabled=plan["registered_warm_start"]["enabled"]
    representative=min(p["plan"]["seed"] for p in plan["jobs"] if p["plan"]["method"]=="ppo"
                       and all(p["plan"][k] is True for k in ("message_passing","trial_history","contract_features"))) if enabled else None
    for row in rows:
        task=definitions[row["task_id"]]
        if (row["onnx_sha256"]!=task["onnx_sha256"] or row["samples_sha256"]!=task["samples_sha256"]
                or not _zero(row["native_vitis_calls"]) or row["initial_host_float_check"]["accepted"] is not True):
            raise ValueError("Source preflight task or host-check mismatch")
        packages=row["source_packages"]
        hashes={v["state_sha256"] for v in packages}
        if len(hashes)!=len(packages) or any(
            v["evidence"]!="E1-source-ready-for-vitis" or not _zero(v["native_vitis_calls"])
            or not all(_digest(v[k]) for k in ("state_sha256","cpp_sha256","testbench_sha256","tcl_sha256"))
            for v in packages):
            raise ValueError("Invalid original source package inventory")
        if not {row["initial_state_sha256"],row["preview_state_sha256"]}<=hashes:
            raise ValueError("Missing initial/preview source packages")
        walk=row["source_only_novel_walk"];states=walk["states"];walk_hashes={r["state_sha256"] for r in states}
        if (walk["steps"]!=n or len(states)!=n or len(walk_hashes)!=n or not all(map(_digest,walk_hashes))
                or not _zero(walk["native_vitis_calls"]) or not _zero(walk["policy_updates"])
                or walk["initial_state_sha256"] in walk_hashes or walk["initial_state_sha256"]!=row["initial_state_sha256"]):
            raise ValueError("Missing complete source-only episode-sized architecture witness")
        warm=row["source_only_warm_start"]
        if not enabled:
            if warm is not None:raise ValueError("Unregistered warm-source witness")
            continue
        if not isinstance(warm,dict):raise ValueError("Missing registered warm-source witness")
        depth=warm["max_source_edits"];variants=warm["macro_representation_variants"];pool=warm["source_pool_state_sha256"]
        if (type(depth) is not int or not 4<=depth<=32 or warm["representative_seed"]!=representative
                or not _zero(warm["native_vitis_calls"]) or not _zero(warm["policy_updates"])
                or [v["variant"] for v in variants]!=list(VARIANTS)
                or warm["source_pool_seed"]!=source_pool_seed(representative,row["task_id"])
                or warm["source_pool_preflight_size"]!=SOURCE_POOL_SIZE or len(pool)!=SOURCE_POOL_SIZE
                or not set(pool)<=hashes):
            raise ValueError("Invalid warm-source cohort")
        initial={v["initial_policy_sha256"] for v in variants}
        if len(initial)!=1 or not all(map(_digest,initial)):
            raise ValueError("Macro ablations do not share original initial tensors")
        for v in variants:
            if (not _zero(v["native_vitis_calls"]) or not _zero(v["policy_updates"])
                    or not {v["greedy_state_sha256"],v["sampled_state_sha256"]}<=hashes):
                raise ValueError("Macro source witness not packaged")
            _termination(v["greedy_termination"],depth,sampled=False)
            _termination(v["sampled_termination"],depth,sampled=True)
    return {"tasks_checked":len(rows),"warm_tasks_checked":len(rows) if enabled else 0,
            "native_calls_by_validation":0,"receipt_consistency_not_native_qualification":True}
