from datetime import date

import pytest
from pydantic import ValidationError

from crossword.gated import exclusive_run, stats, write_log
from crossword.models import Attempt, Puzzle
from crossword.play import record
from crossword.policy import Policy, learn
from crossword.reflection import Proposal, reflection_input


def test_opposing_updates_and_positive_penalties(pool):
    policy = Policy()
    board = policy.build(pool)
    # Three correct, five missed versus eight correct. The sports and entertainment
    # specialists want opposite changes for a topic missed by the first player.
    words = board.words
    plays = []
    for persona, misses in [
        ("sports_fan", {0, 1, 3, 4, 6}),
        ("entertainment_fan", set()),
        ("current_affairs_fan", {0, 1}),
    ]:
        attempts = [
            Attempt(word=w.id, guess="" if i in misses else w.answer)
            for i, w in enumerate(words)
        ]
        plays.append(record(persona, attempts, board))
    _, feedback = learn(policy, words, plays)
    topic = words[0].topic
    assert 2 in feedback.signals[topic] and -2 in feedback.signals[topic]
    puzzle = Puzzle(
        puzzle_id="train", news_date=date(2026, 1, 1), plays=plays, **board.model_dump()
    )
    assert stats([puzzle, puzzle])["mean_penalty"] == 4
    data = reflection_input(policy, [puzzle, puzzle])
    assert [t["penalty"] for t in data["traces"]] == [2, 2, 0] * 2
    assert all(t["gave_up_at"] is None for t in data["traces"])
    assert sum(a["miss"] for a in data["traces"][0]["attempts"]) == 5
    assert all(set(word) == {"id", "topic", "clue", "answer"} for word in data["words"])


def test_only_bounded_policy_edits():
    policy = Policy()
    edit = {"setting": "direct", "topic": "sports", "value": 0.7}
    other = {"setting": "headlines", "topic": None, "value": 0.3}

    def apply(changes):
        return Proposal(explanation="Sports clues were too hard", changes=changes).apply(policy)

    updated = apply([edit, other])
    assert policy.direct["sports"] == 0.5
    assert updated.direct["sports"] == 0.7 and updated.headlines == 0.3
    for changes in [
        [],
        [edit, edit],
        [edit, other, edit],
        [{**edit, "value": 0.5}],
        [{**edit, "setting": "player"}],
        [{**edit, "value": 1.1}],
        [{**other, "topic": "sports"}],
    ]:
        with pytest.raises((ValidationError, ValueError)):
            apply(changes)


def test_interrupted_replay_preserves_progress(tmp_path):
    with (
        exclusive_run(tmp_path),
        pytest.raises(ValueError, match="active run"),
        exclusive_run(tmp_path),
    ):
        pytest.fail("Concurrent writes allowed")
    with exclusive_run(tmp_path):
        rows = [{"round": 1}, {"round": 2}]
        assert write_log(tmp_path, rows, "log.jsonl")
        assert not write_log(tmp_path, rows[:1], "log.jsonl")
        assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 2
        with pytest.raises(ValueError, match="Replay mismatch"):
            write_log(tmp_path, [{"round": 9}], "log.jsonl")


def test_gate_retains_only_strict_improvements(tmp_path, monkeypatch):
    from crossword import gated
    from crossword.demo import fixture
    from crossword.play import Suggestion

    class Reviewer:
        def __init__(self):
            self.inputs = []

        def reflect(self, label, policy, games):
            self.inputs.append(policy.headlines)
            value = 0.6 if label == "train-1" else 0.7
            return Proposal(
                explanation="Favor headline terms.",
                changes=[{"setting": "headlines", "topic": None, "value": value}],
            )

    class Player:
        def read(self, view, trial):
            # Round one improves, two gets worse, the rest tie.
            solve = trial.startswith(("train-1-new", "train-2-old"))
            return [
                Suggestion(word=s.id, options=[answers[s.clue]] if solve else [], confidence=1)
                for s in view.slots
            ]

    def provide(news, creator, day):
        articles, pool = fixture(day)
        for item in pool:
            answers[item.direct] = answers[item.indirect] = item.answer
        return articles, pool

    answers = {}
    reviewer = Reviewer()
    monkeypatch.setattr(gated, "connect", lambda calls: (None, reviewer, Player()))
    monkeypatch.setattr(gated, "make_pool", provide)
    checker = tmp_path / "check.py"
    checker.touch()
    result = gated.experiment(tmp_path / "run", date(2026, 1, 10), checker)
    assert result["accepted"] == 1
    assert reviewer.inputs == [0.5, 0.6, 0.6, 0.6, 0.6]
    assert not result["improved"] and result["initial_mean"] == result["final_mean"]
