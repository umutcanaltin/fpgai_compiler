"""Long log and atomic journal receipt regression fixtures."""
import json
import pytest
from rl_environment.evaluation.hardware_paper_io import read_final_json,publish_json_new

def test_long_progress_log_does_not_count_toward_final_result_limit(tmp_path):
    p=tmp_path/"stdout.log"
    value={"status":"AUDITED_COMPLETE","data":"x"*100}
    p.write_bytes(("progress ç\n"*20000).encode()+b'{"earlier":true}\n'+json.dumps(value,indent=2).encode()+b"\n")
    assert p.stat().st_size>10000
    assert read_final_json(p,max_bytes=1024,initial_bytes=16)==value
    p.write_text('{"earlier":true}\n{"broken":')
    with pytest.raises(ValueError):read_final_json(p,max_bytes=1024,initial_bytes=16)

def test_partial_line_not_mistaken_for_final_json(tmp_path):
    p=tmp_path/"stdout.log";p.write_text('prefix {"not_a_result":true}\n')
    with pytest.raises(ValueError):read_final_json(p,max_bytes=1024,initial_bytes=16)
    p.write_text('{"payload":"'+("x"*300)+'"}\n')
    with pytest.raises(ValueError):read_final_json(p,max_bytes=128,initial_bytes=16)

def test_atomic_receipt_is_create_only(tmp_path):
    stage=tmp_path/"stage";stage.mkdir()
    dest=stage/"completed.json"
    with pytest.raises(ValueError):publish_json_new(dest,{"bad":float("nan")},staging_root=tmp_path)
    assert not dest.exists() and list(stage.iterdir())==[]
    publish_json_new(dest,{"status":"complete"},staging_root=tmp_path)
    assert json.loads(dest.read_text())=={"status":"complete"}
    with pytest.raises(FileExistsError):publish_json_new(dest,{"status":"changed"},staging_root=tmp_path)
    assert json.loads(dest.read_text())=={"status":"complete"}


@pytest.mark.parametrize("bad",['{"status":"ok","status":"failed"}','{"latency":NaN}','{"latency":Infinity}','{"latency":1e999}'])
def test_final_json_refuses_invalid_numeric_and_duplicate_fields(tmp_path,bad):
    from rl_environment.evaluation.hardware_paper_io import final_json,read_final_json
    text='{"progress":1}\n'+bad+'\n'
    path=tmp_path/"stdout.log";path.write_text(text)
    with pytest.raises(ValueError):final_json(text)
    with pytest.raises(ValueError):read_final_json(path)
