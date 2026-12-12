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
        return before
    invocation = case / "vitis_invocation.json"
    if invocation.is_symlink() or not invocation.is_file():
        raise ValueError("Missing original invocation for compact retention")
    native = json.loads(invocation.read_text())
    if native.get("tool") != "vitis_hls" or native.get("completed_successfully") is not True:
        raise ValueError("Retention requires a completed original Vitis invocation")
    keep, discard = _partition(project)
    if not discard:
        return before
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
    moved = []
    try:
        for p in discard:
            dest = pending / p.relative_to(project)
            dest.parent.mkdir(parents=True, exist_ok=True)
            p.rename(dest)
            moved.append((p, dest))
        after = replay()
        if after != before or _fingerprints(case, sources + keep) != retained:
            raise ValueError("Compact case audit or retained original bytes differ")
        removed_bytes = _bytes(pending)
        _publish(receipt, {
            "schema":"fpgai-research/rl-hls-retention/v1",
            "policy":"compact_original_evidence",
            "original_case_bytes":original_bytes,
            "discarded_regular_file_bytes":removed_bytes,
            "retained_case_bytes_before_receipt":original_bytes-removed_bytes,
            "removed_project_paths":relative,
            "retained_sha256":retained,
            "original_audit_sha256":sha256(json.dumps(before, sort_keys=True,
                separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
            "identical_independent_replay":True,
            "vendor_calls_by_retention":0,
        })
    except BaseException:
        # Never destroy the only copy on exception. If the receipt already
        # exists, the transaction is committed and quarantine is disposable.
        if not receipt.exists():
            for p, dest in reversed(moved):
                dest.rename(p)
            shutil.rmtree(pending)
        raise
    shutil.rmtree(pending)
    return before
