"""CPU-only retention mechanics fixtures; not vendor evidence."""
import hashlib
import json
from pathlib import Path
import pytest
from rl_environment.infrastructure.hardware_retention import (
    compact_finished_case, require_free_space, PROJECT, PENDING, RECEIPT,
    recover_retention, verify_retention_receipt, TRANSACTION,
)


def fixture(tmp_path):
    case=tmp_path/"case"
    case.mkdir()
    def write(name,data):
        p=case/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
    for name in ("model.cpp","tb.cpp","run_hls.tcl","manifest.json","hardware_action.json"):
        write(name,b"original")
    stdout=write("logs/vitis.stdout.log",b"stdout")
    stderr=write("logs/vitis.stderr.log",b"stderr")
    xml=write(PROJECT/"solution1/syn/report/fpgai_model_csynth.xml",b"xml")
    log=write(PROJECT/"solution1/csim/build/csim_results.log",b"log")
    rtl=write(PROJECT/"solution1/syn/verilog/model.v",b"rtl")
    rom=write(PROJECT/"solution1/syn/verilog/weights.dat",b"rom")
    write(PROJECT/"solution1/syn/vhdl/model.vhd",b"vhdl")
    write(PROJECT/"solution1/csim/build/model.o",b"0"*5000)
    write(PROJECT/"solution1/.autopilot/db/cache",b"1"*5000)
    native={"tool":"vitis_hls","completed_successfully":True,
            "stdout_sha256":stdout,"stderr_sha256":stderr,
            "fresh_report_sha256":{"csynth_xml":xml,"csim_results":log},
            "rtl_output_sha256":{"model.v":rtl},"rom_output_sha256":{"weights.dat":rom}}
    write("vitis_invocation.json",json.dumps(native).encode())
    audit={"original_vitis_completed_successfully":True,"qualified":False}
    return case,audit


def test_compact_keeps_all_attested_paths_and_removes_work_files(tmp_path):
    case,audit=fixture(tmp_path)
    def replay():
        assert not (case/PROJECT/"solution1/csim/build/model.o").exists()
        assert (case/PROJECT/"solution1/csim/build/csim_results.log").read_bytes()==b"log"
        assert (case/PROJECT/"solution1/syn/verilog/weights.dat").read_bytes()==b"rom"
        assert (case/PROJECT/"solution1/syn/vhdl/model.vhd").read_bytes()==b"vhdl"
        return audit
    assert compact_finished_case(case,audit,replay=replay)==audit
    receipt=json.loads((case/RECEIPT).read_text())
    assert receipt["discarded_regular_file_bytes"]==10000
    assert receipt["identical_independent_replay"] is True
    assert not (case/PENDING).exists()
    assert not (case/PROJECT/"solution1/.autopilot").exists()
    for rel,digest in receipt["retained_sha256"].items():
        assert hashlib.sha256((case/rel).read_bytes()).hexdigest()==digest
    with pytest.raises(FileExistsError):
        compact_finished_case(case,audit,replay=replay)


def test_failed_replay_restores_discarded_bytes(tmp_path):
    case,audit=fixture(tmp_path)
    with pytest.raises(ValueError,match="differ"):
        compact_finished_case(case,audit,replay=lambda:{**audit,"qualified":True})
    assert (case/PROJECT/"solution1/csim/build/model.o").stat().st_size==5000
    assert (case/PROJECT/"solution1/.autopilot/db/cache").stat().st_size==5000
    assert not (case/PENDING).exists()
    assert not (case/RECEIPT).exists()


def test_failed_process_keeps_project(tmp_path):
    case,audit=fixture(tmp_path)
    audit["original_vitis_completed_successfully"]=False
    assert compact_finished_case(case,audit,replay=lambda:pytest.fail("unexpected replay"))==audit
    assert (case/PROJECT/"solution1/csim/build/model.o").exists()


def test_changed_attested_report_prevents_deletion(tmp_path):
    case,audit=fixture(tmp_path)
    (case/PROJECT/"solution1/syn/report/fpgai_model_csynth.xml").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="changed"):
        compact_finished_case(case,audit,replay=lambda:audit)
    assert (case/PROJECT/"solution1/csim/build/model.o").exists()


def test_retained_symlink_refused(tmp_path):
    case,audit=fixture(tmp_path)
    p=case/PROJECT/"solution1/syn/verilog/model.v"
    p.unlink()
    p.symlink_to(case/"model.cpp")
    with pytest.raises(ValueError,match="Symlink"):
        compact_finished_case(case,audit,replay=lambda:audit)
    assert (case/PROJECT/"solution1/csim/build/model.o").exists()


def test_scratch_reserve_fails_before_allocation(tmp_path):
    p=tmp_path/"not-created"
    with pytest.raises(OSError,match="scratch reserve"):
        require_free_space(p,minimum=10**30)
    assert not p.exists()


def test_retained_bytes_verified_on_later_audit(tmp_path):
    case,audit=fixture(tmp_path)
    compact_finished_case(case,audit,replay=lambda:audit)
    verify_retention_receipt(case,audit)
    with pytest.raises(ValueError,match="independent audit"):
        verify_retention_receipt(case,{**audit,"qualified":True})
    (case/PROJECT/"solution1/syn/verilog/model.v").write_bytes(b"changed")
    with pytest.raises(ValueError,match="evidence differs"):
        verify_retention_receipt(case,audit)


def test_recover_uncommitted_move_without_vendor(tmp_path):
    case,audit=fixture(tmp_path)
    rel="solution1/csim/build/model.o"
    pending=case/PENDING
    dest=pending/rel
    dest.parent.mkdir(parents=True)
    (pending/TRANSACTION).write_text(json.dumps({"removed_project_paths":[rel]}))
    (case/PROJECT/rel).rename(dest)
    assert recover_retention(case)=="UNCOMMITTED_COMPACTION_ORIGINAL_PROJECT_RESTORED"
    assert (case/PROJECT/rel).stat().st_size==5000
    assert not pending.exists()


def test_recover_committed_quarantine_checks_retained_bytes(tmp_path,monkeypatch):
    case,audit=fixture(tmp_path)
    import shutil
    original=shutil.rmtree
    def interrupt(path,*args,**kwargs):
        if Path(path)==case/PENDING:
            raise OSError("interrupted cleanup")
        return original(path,*args,**kwargs)
    with monkeypatch.context() as m:
        m.setattr(shutil,"rmtree",interrupt)
        with pytest.raises(OSError,match="interrupted cleanup"):
            compact_finished_case(case,audit,replay=lambda:audit)
    assert (case/RECEIPT).is_file()
    assert recover_retention(case)=="COMMITTED_COMPACTION_QUARANTINE_REMOVED"
    verify_retention_receipt(case,audit)
    assert not (case/PENDING).exists()


def test_compact_replay_refuses_reintroduced_temporary_files(tmp_path):
    case,audit=fixture(tmp_path)
    compact_finished_case(case,audit,replay=lambda:audit)
    p=case/PROJECT/"solution1/csim/build/model.o"
    p.write_bytes(b"reintroduced")
    with pytest.raises(ValueError,match="Disposable project paths"):
        verify_retention_receipt(case,audit)
