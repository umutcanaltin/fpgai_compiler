"""Independent report regeneration comparison tests (synthetic files)."""
import json
import pytest
from rl_environment.evaluation.hardware_paper_verification import compare_reports,verify_summary,file_sha


def fixture(root,figure):
    root.mkdir()
    (root/"values.csv").write_text("latency,qualified\n4,True\n")
    (root/"summary.json").write_text('{"complete":true,"latency":4}')
    (root/"figure.svg").write_text(figure)
    manifest={"complete_audited_experiment":True,"files_sha256":{p.name:file_sha(p) for p in root.iterdir()}}
    (root/"publication_manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_regenerated_data_and_figure_metadata_are_separate(tmp_path):
    a,b=tmp_path/"a",tmp_path/"b"
    ma=fixture(a,"original rendering metadata")
    mb=fixture(b,"regenerated rendering metadata")
    result=compare_reports(a,b)
    assert result["compared_tables_and_json"]==["publication_manifest.json","summary.json","values.csv"]
    assert result["figure_inventory_and_nonempty_checked"]==["figure.svg"]
    verify_summary(ma,mb,publication=True)
    with pytest.raises(ValueError):verify_summary(ma,mb)
    (b/"values.csv").write_text("latency,qualified\n5,True\n")
    with pytest.raises(ValueError):compare_reports(a,b)


def test_missing_or_changed_structured_result_blocks_verification(tmp_path):
    a,b=tmp_path/"a",tmp_path/"b"
    fixture(a,"figure");fixture(b,"figure")
    (b/"figure.svg").unlink()
    with pytest.raises(ValueError,match="inventory differs"):compare_reports(a,b)
    (b/"figure.svg").write_text("figure")
    (b/"summary.json").write_text('{"complete":false}')
    with pytest.raises(ValueError):compare_reports(a,b)
    with pytest.raises(ValueError,match="stage result differs"):verify_summary({"qualified":True},{"qualified":False})
