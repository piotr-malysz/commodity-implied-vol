import pytest

from impvol import cli, guard
from impvol.config import RESULTS, Config
from impvol.data import load_market_data


def test_the_holdout_is_scored_once(tmp_path):
    guard.require_unscored("holdout", results=tmp_path)
    guard.mark_scored("holdout", tmp_path)
    with pytest.raises(guard.AlreadyScored):
        guard.require_unscored("holdout", results=tmp_path)
    guard.require_unscored("holdout", force=True, results=tmp_path)
    guard.mark_scored("holdout", tmp_path, note="rerun")
    assert len(guard.marker("holdout", tmp_path).read_text().splitlines()) == 2


def test_the_command_refuses_a_second_run_with_a_message(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("impvol.study.compute", lambda *a, **k: pytest.fail("read the data"))
    guard.mark_scored("holdout", RESULTS)
    assert cli.main(["run", "--sample", "holdout"]) == 1
    assert "scored already" in capsys.readouterr().err


def test_the_research_sample_can_be_rerun(tmp_path):
    guard.mark_scored("research", tmp_path)
    guard.require_unscored("research", results=tmp_path)
    assert not guard.marker("research", tmp_path).exists()


def test_reports_cannot_read_the_holdout_before_it_is_scored(tmp_path):
    guard.require_open("2018-12-31", tmp_path)
    with pytest.raises(guard.NotScoredYet):
        guard.require_open("2019-01-01", tmp_path)
    guard.mark_scored("holdout", tmp_path)
    guard.require_open("2026-11-30", tmp_path)


def test_the_oil_report_stops_before_downloading_anything(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("impvol.data.load_history", lambda *a, **k: pytest.fail("read the data"))
    with pytest.raises(guard.NotScoredYet):
        load_market_data(Config(ticker="USO", vix_ticker="^OVX", start="2008-01-01", end="2025-01-01"))
