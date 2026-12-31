import json
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crossword.cli import app
from crossword.demo import fixture, lexical_reader
from crossword.experiment import run
from crossword.models import Puzzle
from crossword.play import validate

DAY = date(2026, 1, 9)


def test_demo_and_resume(tmp_path):
    days = []

    def source(day):
        days.append(day)
        if len(days) == 4:
            raise RuntimeError("stop")
        return fixture(day)

    with pytest.raises(RuntimeError, match="stop"):
        run(tmp_path, DAY, "demo", "lexical", source, lexical_reader)
    assert len((tmp_path / "improvement_log.jsonl").read_text().splitlines()) == 3
    stats = run(tmp_path, DAY, "demo", "lexical", source, lexical_reader)
    assert len(set(days)) == 8 and days[3] == days[4]
    assert len(days) == 9
    assert stats["final_plays"] == 9
    logs = [
        json.loads(line)
        for line in (tmp_path / "improvement_log.jsonl").read_text().splitlines()
    ]
    assert len(logs) == 5
    assert sum(entry["loss"] for entry in logs) == stats["training_loss"]
    assert stats["baseline_loss"] == sum(entry["baseline_loss"] for entry in logs)
    assert logs[0]["changes"]

    def forbidden(*args):
        pytest.fail("Unexpected provider call")

    assert run(tmp_path, DAY, "demo", "lexical", forbidden, forbidden) == stats
    with pytest.raises(ValueError, match="fresh output"):
        run(tmp_path, DAY, "live", "other", forbidden, forbidden)


def test_frozen_policy_and_disjoint_dates(tmp_path, monkeypatch):
    from crossword import experiment

    calls = []
    original = experiment.learn

    def track(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(experiment, "learn", track)
    run(tmp_path, DAY, "demo", "lexical", fixture, lexical_reader)
    assert len(calls) == 5
    manifest = json.loads((tmp_path / "run.json").read_text())
    assert set(manifest["training"]).isdisjoint(manifest["final"])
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
    for key in ("GROQ_API_KEY", "WORLD_NEWS_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    Path("private").mkdir()
    Path("private/check_puzzle.py").touch()
    missing = cli.invoke(app, ["run", "--submission", "2025-01-01"])
    assert missing.exit_code and "GROQ_API_KEY" in missing.output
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
