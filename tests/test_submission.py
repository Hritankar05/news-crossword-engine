"""Check the published evidence without private inputs, provider keys or network access."""

import json
from pathlib import Path

from crossword.experiment import scores
from crossword.models import Puzzle
from crossword.play import validate
from crossword.policy import Policy

SUBMISSION = Path(__file__).resolve().parents[1] / "submission"


def test_submission_matches_frozen_run():
    finals = [f"final-{i}.json" for i in range(1, 4)]
    assert {p.name for p in SUBMISSION.iterdir() if not p.name.startswith(".")} == {
        *finals,
        "policy.json",
        "report.md",
        "summary.json",
        "improvement_log.jsonl",
    }
    summary = json.loads((SUBMISSION / "summary.json").read_text())
    log = [
        json.loads(line)
        for line in (SUBMISSION / "improvement_log.jsonl").read_text().splitlines()
    ]
    assert [r["date"] for r in log] == summary["plan"]["training"]
    assert [r["round"] for r in log] == [1, 2, 3, 4, 5]
    policy = Policy()
    for entry in log:
        assert entry["policy_before"] == policy.model_dump()
        policy = Policy.model_validate(entry["policy_after"])
    assert policy == Policy.model_validate_json((SUBMISSION / "policy.json").read_text())
    assert policy.probabilities() == summary["probabilities"]["final"]
    for i, filename in enumerate(finals):
        puzzle = Puzzle.model_validate_json((SUBMISSION / filename).read_text())
        validate(puzzle)
        assert puzzle.puzzle_id == Path(filename).stem
        assert puzzle.news_date.isoformat() == summary["plan"]["final"][i]
        assert scores(puzzle) == summary["final_scores"][i]
