import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from crossword.grid import solve, validate_board
from crossword.models import Attempt, Candidate


def build(pool):
    return solve(pool, {p.answer: p.direct for p in pool}, lambda p, chosen: 0.0)


def test_round_trip_and_corrupt_grid(pool):
    board = build(pool)
    assert board == build(pool)
    validate_board(board)
    assert len({w.id for w in board.words}) == 8
    broken = board.model_copy(
        update={"grid": [line.replace("A", "Z").replace("E", "Z") for line in board.grid]}
    )
    with pytest.raises(ValueError):
        validate_board(broken)
    bad = board.words[0].model_copy(update={"id": "8D"})
    with pytest.raises(ValueError):
        validate_board(board.model_copy(update={"words": [bad, *board.words[1:]]}))


def test_reject_unverified_candidates(pool):
    for change in [{"evidence": "invented"}, {"direct": "A cricket clue"}, {"answer": "AB"}]:
        with pytest.raises(ValidationError):
            Candidate.model_validate({**pool[0].model_dump(), **change})


def test_exhausted_search(pool):
    with pytest.raises(ValueError, match="No connected"):
        build(pool[:3])


@given(st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ", min_size=3, max_size=9))
def test_guesses(answer):
    assert Attempt(word="1A", guess=answer).guess == answer


@pytest.mark.parametrize("clue", ["A cricketer retires", "A crick-et match", "Crick et al."])
def test_masked_answers_are_still_leaks(pool, clue):
    with pytest.raises(ValidationError, match="Answer appears"):
        Candidate.model_validate({**pool[0].model_dump(), "direct": clue})


def test_diverse_boards_and_sparse_fallback():
    from datetime import date

    from crossword.demo import fixture
    from crossword.grid import solve_many

    _, pool = fixture(date(2026, 1, 1))
    boards = solve_many(pool)
    assert len(boards) == len({tuple(b.grid) for b in boards}) == 40
    assert len({tuple(sorted(w.topic for w in b.words)) for b in boards}) > 1
    for board in boards:
        validate_board(board)
    assert len(solve_many(pool, global_budget=1)) == 1
    with pytest.raises(ValueError, match="No connected"):
        solve_many(pool[:7])
