"""Read-only original report replay with a simulated report writer."""
import json
from hashlib import sha256
from pathlib import Path
import pytest
from rl_environment.experiments.hardware_paper_report_replay import replay_report


def fixture(root):
    output=root/"report";output.mkdir()
    original={"complete_matched_cohort":True,"latency":4}
    def write(dest,value):
        (dest/"summary.json").write_text(json.dumps(value))
        (dest/"values.csv").write_text("latency\n"+str(value["latency"])+"\n")
    write(output,original)
    stage={"id":"search.warm.report","mode":"read_only","argv":["-m","fixture","--report",str(output)],
           "max_hls_calls":0,"max_vivado_calls":0}
    def artifacts(root,stage):
        return {p.name:sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}
    def invoke(tmp,command,skipped,ident):
        assert skipped is None and "--authorize-calls" not in command
        dest=Path(command[-1]);assert dest!=output
        dest.mkdir();write(dest,original)
        return original
    return stage,original,output,dict(invoke=invoke,read_json=lambda p:json.loads(p.read_text()),artifacts=artifacts)


def test_existing_complete_report_can_be_replayed_without_overwrite(tmp_path):
    stage,original,output,kw=fixture(tmp_path)
    before=kw["artifacts"](tmp_path,stage)
    result,comparison=replay_report(tmp_path,stage,**kw)
    assert result==original and comparison["compared_tables_and_json"]==["summary.json","values.csv"]
    assert kw["artifacts"](tmp_path,stage)==before
    assert list(tmp_path.iterdir())==[output]


def test_partial_or_changed_report_and_wrong_stage_refused(tmp_path):
    stage,original,output,kw=fixture(tmp_path)
    with pytest.raises(ValueError,match="stage result"):replay_report(tmp_path,stage,original={"wrong":True},**kw)
    (output/"values.csv").write_text("latency\n99\n")
    with pytest.raises(ValueError,match="CSV differs"):replay_report(tmp_path,stage,**kw)
    (output/"values.csv").unlink()
    with pytest.raises(ValueError,match="inventory differs"):replay_report(tmp_path,stage,**kw)
    with pytest.raises(ValueError,match="read-only"):replay_report(tmp_path,{**stage,"mode":"phase"},**kw)
