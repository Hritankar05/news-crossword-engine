import json
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crossword import runner
from crossword.cli import app
from crossword.demo import fixture
from crossword.models import Puzzle
from crossword.play import validate
from crossword.policy import Policy

DAY = date(2026, 1, 9)


def test_demo_and_resume(tmp_path, monkeypatch):
    days: list[date] = []

    def source(day):
        days.append(day)
        if len(days) == 4:
            raise RuntimeError("stop")
        return fixture(day)

    monkeypatch.setattr(runner, "fixture", source)
    with pytest.raises(RuntimeError, match="stop"):
        runner.experiment(tmp_path, DAY, None, demo=True)
    log = tmp_path / "improvement_log.jsonl"
    prefix = log.read_bytes()
    assert len(prefix.splitlines()) == 3
    stats = runner.experiment(tmp_path, DAY, None, demo=True)
    assert len(set(days)) == 11
    assert log.read_bytes().startswith(prefix)
    logs = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(logs) == 5
    assert logs[0]["policy_before"] == Policy().model_dump()
    for previous, current in zip(logs[:-1], logs[1:], strict=True):
        assert previous["policy_after"] == current["policy_before"]
    assert logs[-1]["policy_after"] == json.loads((tmp_path / "policy.json").read_text())
    assert stats["usage"] == {} and len(stats["comparison"]) == 3
    assert len(stats["final_scores"]) == 3
    with pytest.raises(ValueError, match="fresh output"):
        runner.experiment(tmp_path, date(2026, 1, 10), None, demo=True)


def test_frozen_policy_and_disjoint_dates(tmp_path, monkeypatch):
    calls: list[int] = []
    original = Policy.update

    def track(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(Policy, "update", track)
    runner.experiment(tmp_path, DAY, None, demo=True)
    assert len(calls) == 5
    manifest = json.loads((tmp_path / "run.json").read_text())
    assert len(set(manifest["training"] + manifest["comparison"] + manifest["final"])) == 11
    assert manifest["final"][-1] == "2026-01-08"
    for i, day in enumerate(manifest["final"], 1):
        puzzle = Puzzle.model_validate_json((tmp_path / f"final-{i}.json").read_text())
        assert str(puzzle.news_date) == day
        assert puzzle.puzzle_id == f"final-{i}"
        validate(puzzle)
        altered = puzzle.plays[0].model_copy(update={"words_solved": -1})
        with pytest.raises(ValueError, match="Score"):
            validate(puzzle.model_copy(update={"plays": [altered, *puzzle.plays[1:]]}))


def test_cli(tmp_path: Path, monkeypatch):
    cli = CliRunner()
    monkeypatch.chdir(tmp_path)
    for key in (
        "COHERE_API_KEY",
        "WORLD_NEWS_API_KEY",
        "FREEMODEL_IN_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    Path("private").mkdir()
    Path("private/check_puzzle.py").touch()
    missing = cli.invoke(app, ["run", "--submission", "2025-01-01"])
    assert missing.exit_code and "COHERE_API_KEY" in missing.output
    result = cli.invoke(app, ["demo"])
    assert result.exit_code == 0 and "DEMO" in result.output
    files = sorted(str(p) for p in Path("outputs/demo").glob("final-*.json"))
    assert len(files) == 3
    assert cli.invoke(app, ["validate", *files]).exit_code == 0
    assert cli.invoke(app, ["inspect", files[0], "--reveal"]).exit_code == 0
    checker = Path("checker.py")
    checker.write_text("raise SystemExit(2)")
    failed = cli.invoke(app, ["validate", *files, "--checker", str(checker)])
    assert failed.exit_code and "External checker failed" in failed.output
