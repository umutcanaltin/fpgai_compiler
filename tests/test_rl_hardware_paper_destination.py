"""Prospective bundle destination tests; no native work or allocation."""
import pytest
from rl_environment.evaluation.hardware_paper_destination import fresh_bundle


def test_future_registered_report_and_journal_paths_reserved(tmp_path):
    root=tmp_path/"paper";root.mkdir()
    planned=root/"clock_comparison"
    schedule={"stages":[{"argv":["-m","fixture","--root",str(root),"--output",str(planned)]}]}
    for path in (planned,root/"paper_campaign_journal",root/".paper_campaign_journal.warm-locks"):
        with pytest.raises(ValueError,match="overlaps"):fresh_bundle(root,path,schedule)
    assert fresh_bundle(root,root/"results",schedule)==root/"results"
    assert fresh_bundle(root,tmp_path/"external"/"results",schedule)==tmp_path/"external"/"results"
    assert list(root.iterdir())==[]


def test_unsafe_parent_and_symlink_alias_refused(tmp_path):
    root=tmp_path/"paper";root.mkdir()
    alias=tmp_path/"alias";alias.symlink_to(root,target_is_directory=True)
    file=tmp_path/"file";file.write_text("not a directory")
    for path in (alias/"bundle",file/"bundle",root/"nested"/"bundle"):
        with pytest.raises((OSError,ValueError)):fresh_bundle(root,path,{"stages":[]})
