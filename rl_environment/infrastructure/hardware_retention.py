"""Evidence-preserving native HLS retention, without running a vendor tool.

Only a newly finished private native case may be compacted. Keep the original
project-relative paths used by report parsers, receipt hashes and later routing.
A same-volume quarantine preserves discarded bytes until the identical audit
and all retained hashes have been checked. No destructive recovery is automatic.
"""
from pathlib import Path
from hashlib import sha256
import json
import os
import shutil
import stat

PROJECT = Path("fpgai_hls_project")
KEEP = tuple(Path("solution1") / p for p in (
    "syn/report", "syn/verilog", "syn/vhdl", "csim/report",
    "csim/build/csim_results.log",
))
PENDING = ".fpgai-retention-pending"
RECEIPT = "hardware_retention.json"
TRANSACTION = "transaction.json"
MIN_FREE_BYTES = 1024**3


def _digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def _bytes(path):
    total = 0
    for folder, dirs, names in os.walk(path, followlinks=False):
        for name in names:
            p = Path(folder) / name
            if stat.S_ISREG(p.lstat().st_mode):
                total += p.stat().st_size
    return total


def require_free_space(path, *, minimum=MIN_FREE_BYTES):
    """Check scratch headroom before allocating a new original case."""
    path = Path(path).absolute()
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free
    if free < minimum:
        raise OSError(f"Native HLS scratch reserve: need {minimum} bytes, free {free}")


def _regular_tree(root):
    """Fail closed on links or special files in retained evidence."""
    if root.is_symlink():
        raise ValueError(f"Symlink in retained HLS evidence: {root}")
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise ValueError(f"Not regular retained HLS evidence: {root}")
    result = []
    for p in sorted(root.iterdir()):
        result.extend(_regular_tree(p))
    return result


def _partition(project):
    keep, discard = [], []
    def visit(folder):
        for p in sorted(folder.iterdir()):
            rel = p.relative_to(project)
            if any(rel == k or k in rel.parents for k in KEEP):
                keep.extend(_regular_tree(p))
            elif any(rel in k.parents for k in KEEP):
                if p.is_symlink() or not p.is_dir():
                    raise ValueError(f"Unsafe ancestor of HLS evidence: {p}")
                visit(p)
            else:
                discard.append(p)
    visit(project)
    return keep, discard


def _fingerprints(case, paths):
    return {str(p.relative_to(case)): _digest(p) for p in paths}


def _publish(path, value):
    tmp = path.parent / (path.name + ".tmp")
    with tmp.open("x", encoding="utf-8") as out:
        json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def _audit_digest(audit):
    return sha256(json.dumps(audit, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _safe_rel(value):
    p = Path(value)
    if not isinstance(value, str) or not p.parts or p.is_absolute() or ".." in p.parts or str(p) != value:
        raise ValueError("Unsafe retention relative path")
    return p


def _check_path(root, relative):
    p = root
    for part in relative.parts:
        p = p / part
        if p.is_symlink():
            raise ValueError("Symlink in retained evidence path")
    return p


def verify_retention_receipt(case, audit=None):
    """Check original retained bytes and optionally the independent audit."""
    case = Path(case).absolute()
    receipt = case / RECEIPT
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError("Missing or unsafe compact retention receipt")
    value = json.loads(receipt.read_text())
    if (value.get("schema") != "fpgai-research/rl-hls-retention/v1"
            or value.get("policy") != "compact_original_evidence"
            or value.get("identical_independent_replay") is not True
            or type(value.get("vendor_calls_by_retention")) is not int
            or value["vendor_calls_by_retention"] != 0):
        raise ValueError("Invalid compact retention receipt")
    paths = value.get("retained_sha256")
    if not isinstance(paths, dict) or not paths:
        raise ValueError("Missing retained original hash inventory")
    # Reject leftovers even when all retained hashes match. This catches
    # accidental reintroduction of disposable compilation directories.
    project = case / PROJECT
    if project.is_symlink() or not project.is_dir():
        raise ValueError("Missing or unsafe compact project")
    _, remaining = _partition(project)
    if remaining:
        raise ValueError("Disposable project paths remain after compact retention")
    for rel, digest in paths.items():
        p = _check_path(case, _safe_rel(rel))
        if not p.is_file() or _digest(p) != digest:
            raise ValueError("Retained original evidence differs: " + rel)
    if audit is not None and value.get("original_audit_sha256") != _audit_digest(audit):
        raise ValueError("Compact case independent audit differs from original")
    return value


def _restore(case, pending, relative):
    # Infer progress from the filesystem, NOT an in-memory list updated after
    # rename. An interrupt between rename and bookkeeping cannot lose bytes.
    for rel in reversed(relative):
        p = case / PROJECT / _safe_rel(rel)
        dest = pending / _safe_rel(rel)
        if dest.exists() or dest.is_symlink():
            if p.exists() or p.is_symlink():
                raise ValueError("Both original and quarantined paths exist; manual inspection required")
            dest.rename(p)
        elif not (p.exists() or p.is_symlink()):
            raise ValueError("Missing both original and quarantined path; manual inspection required")
    shutil.rmtree(pending)


def recover_retention(case):
    """Explicit offline recovery only; never retry the original vendor call."""
    case = Path(case).absolute()
    pending = case / PENDING
    if case.resolve() != case or pending.is_symlink() or not pending.is_dir():
        raise ValueError("No safe pending retention transaction")
    plan = pending / TRANSACTION
    if plan.is_symlink() or not plan.is_file():
        raise ValueError("Missing transaction plan; preserve quarantine for manual inspection")
    relative = json.loads(plan.read_text())["removed_project_paths"]
    if not isinstance(relative, list) or len(set(relative)) != len(relative):
        raise ValueError("Invalid retention transaction paths")
    for rel in relative:
        path = _safe_rel(rel)
        if any(path == k or k in path.parents or path in k.parents for k in KEEP):
            raise ValueError("Transaction would modify retained evidence")
    receipt = case / RECEIPT
    if receipt.exists() or receipt.is_symlink():
        value = verify_retention_receipt(case)
        if value["removed_project_paths"] != relative:
            raise ValueError("Committed transaction differs from recovery plan")
        shutil.rmtree(pending)
        return "COMMITTED_COMPACTION_QUARANTINE_REMOVED"
    _restore(case, pending, relative)
    return "UNCOMMITTED_COMPACTION_ORIGINAL_PROJECT_RESTORED"


def compact_finished_case(case, before, *, replay):
    """Return original audit unchanged; delete only after identical replay.

    Retain unsuccessful or unsupported cases in full for debugging. A crash
    before publication leaves the moved data in quarantine; after publication
    it leaves a valid compact case plus possibly disposable quarantine bytes.
    Never call on an active or previously registered historical case.
    """
    case = Path(case).absolute()
    project = case / PROJECT
    pending = case / PENDING
    receipt = case / RECEIPT
    if case.resolve() != case or not case.is_dir():
        raise ValueError("Unsafe native HLS case path")
    if pending.exists() or pending.is_symlink() or receipt.exists() or receipt.is_symlink():
        raise FileExistsError("Existing native retention transaction; inspect without retrying")
    if before.get("original_vitis_completed_successfully") is not True:
        return before
    if project.is_symlink() or not project.is_dir():
        raise ValueError("Completed native HLS case has no safe project for compact retention")
    invocation = case / "vitis_invocation.json"
    if invocation.is_symlink() or not invocation.is_file():
        raise ValueError("Missing original invocation for compact retention")
    native = json.loads(invocation.read_text())
    if native.get("tool") != "vitis_hls" or native.get("completed_successfully") is not True:
        raise ValueError("Retention requires a completed original Vitis invocation")
    keep, discard = _partition(project)
    # Retain exact original bytes, including every adjacent RTL asset,
    # even if a future physical adapter cannot currently interpret it.
    sources = [case / n for n in ("model.cpp", "tb.cpp", "run_hls.tcl",
               "manifest.json", "hardware_action.json", "vitis_invocation.json")]
    sources += _regular_tree(case / "logs")
    if any(p.is_symlink() or not p.is_file() for p in sources):
        raise ValueError("Missing original source/log evidence for retention")
    retained = _fingerprints(case, sources + keep)
    # Check every report/RTL/ROM hash originally attested by the runner,
    # independent of whether the current trial is numerically qualified.
    reports = {"csynth_xml":"solution1/syn/report/fpgai_model_csynth.xml",
               "csynth_rpt":"solution1/syn/report/fpgai_model_csynth.rpt",
               "csim_log":"solution1/csim/report/fpgai_model_csim.log",
               "csim_results":"solution1/csim/build/csim_results.log"}
    expected = {}
    for key, digest in native.get("fresh_report_sha256", {}).items():
        if key not in reports:
            raise ValueError("Unsupported original HLS report inventory")
        expected[str(PROJECT / reports[key])] = digest
    for field in ("rtl_output_sha256", "rom_output_sha256"):
        for name, digest in (native.get(field) or {}).items():
            if Path(name).name != name or name in (".", ".."):
                raise ValueError("Unsafe native RTL inventory")
            expected[str(PROJECT / "solution1/syn/verilog" / name)] = digest
    expected.update({"logs/vitis.stdout.log":native.get("stdout_sha256"),
                     "logs/vitis.stderr.log":native.get("stderr_sha256")})
    if any(retained.get(path) != digest or not isinstance(digest, str)
           for path, digest in expected.items()):
        raise ValueError("Original report, log or RTL evidence changed before retention")
    original_bytes = _bytes(case)
    relative = [str(p.relative_to(project)) for p in discard]
    pending.mkdir(mode=0o700)
    try:
        _publish(pending / TRANSACTION, {"removed_project_paths": relative})
    except BaseException:
        # No project bytes have moved yet. Preserve any interrupted plan.
        raise
    try:
        for p in discard:
            dest = pending / p.relative_to(project)
            dest.parent.mkdir(parents=True, exist_ok=True)
            p.rename(dest)
        after = replay()
        if after != before or _fingerprints(case, sources + keep) != retained:
            raise ValueError("Compact case audit or retained original bytes differ")
        removed_bytes = _bytes(pending) - (pending / TRANSACTION).stat().st_size
        _publish(receipt, {
            "schema":"fpgai-research/rl-hls-retention/v1",
            "policy":"compact_original_evidence",
            "original_case_bytes":original_bytes,
            "discarded_regular_file_bytes":removed_bytes,
            "retained_case_bytes_before_receipt":original_bytes-removed_bytes,
            "removed_project_paths":relative,
            "retained_sha256":retained,
            "original_audit_sha256":_audit_digest(before),
            "identical_independent_replay":True,
            "vendor_calls_by_retention":0,
        })
    except BaseException:
        # Never destroy the only copy on exception. If the receipt already
        # exists, the transaction is committed and quarantine is disposable.
        if not receipt.exists():
            _restore(case, pending, relative)
        raise
    shutil.rmtree(pending)
    return before


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Offline interrupted HLS retention recovery; no vendor calls")
    parser.add_argument("--case", required=True)
    parser.add_argument("--recover", action="store_true", required=True)
    args = parser.parse_args()
    print(recover_retention(args.case))
