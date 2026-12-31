import pytest
from hypothesis import given
from hypothesis import strategies as st

from crossword.models import READERS, Attempt
from crossword.play import Suggestion, play, reading, record
from crossword.policy import Policy, adjust, error, learn, loss


@pytest.mark.parametrize("persona", list(READERS))
def test_view_and_stop(pool, persona):
    board = Policy().build(pool)
    articles = [p.article for p in pool]
    view = reading(board, articles, persona)
    assert set(view.slots[0].model_dump()) == {"id", "length", "clue"}
    for line, article in zip(view.news, articles, strict=True):
        assert (article.text in line) == (article.topic == READERS[persona][0])

    def blank(view):
        return [Suggestion(word=s.id, options=[], confidence=0) for s in view.slots]

    p = play(board, articles, persona, blank)
    assert p.gave_up and len(p.attempts) == READERS[persona][1]
    assert p.words_solved == 0
    with pytest.raises(ValueError):
        record(persona, [*p.attempts, Attempt(word=board.words[-1].id, guess="")], board)


def test_reset_and_policy(pool):
    before = Policy()
    board = before.build(pool)

    def trace(persona, correct):
        return record(
            persona,
            [
                Attempt(word=w.id, guess=w.answer if i in correct else "")
                for i, w in enumerate(board.words)
            ],
            board,
        )

    normal = trace("sports_fan", {2, 3, 5, 6, 7})
    assert not normal.gave_up
    plays = [
        normal,
        trace("entertainment_fan", {0, 1, 2, 3}),
        trace("current_affairs_fan", set(range(8))),
    ]
    after, feedback = learn(before, board.words, plays)
    assert loss(plays) == 3
    assert after.specialty["sports"] == before.specialty["sports"]
    assert after.specialty["entertainment"] > before.specialty["entertainment"]
    assert after.specialty["current_affairs"] < before.specialty["current_affairs"]
    assert sum(map(len, feedback.signals.values())) == 12


@given(st.integers(min_value=0, max_value=8), st.floats(min_value=0.1, max_value=0.9))
def test_controller_bounds(score, rate):
    assert 0.1 <= adjust(rate, error(score)) <= 0.9
    assert (error(score) == 0) == (score in (5, 6))
