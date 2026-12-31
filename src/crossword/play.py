"""Only the referee sees the key. Readers rank possible guesses before play."""

from collections.abc import Callable

from pydantic import Field

from .grid import validate_board
from .models import (
    READERS,
    Answer,
    Article,
    Attempt,
    Board,
    Cell,
    Persona,
    Play,
    Puzzle,
    Record,
    contains,
)


class Slot(Record):
    id: str
    clue: str
    length: int


class Reading(Record):
    persona: Persona
    news: list[str]
    slots: list[Slot]


class Suggestion(Record):
    word: str
    options: list[Answer] = Field(max_length=3)
    confidence: float = Field(ge=0, le=1)


type Reader = Callable[[Reading], list[Suggestion]]


def reading(board: Board, news: list[Article], persona: Persona) -> Reading:
    topic, _ = READERS[persona]
    return Reading(
        persona=persona,
        news=[a.source.title + ("\n" + a.text if a.topic == topic else "") for a in news],
        slots=[Slot(id=w.id, clue=w.clue, length=len(w.answer)) for w in board.words],
    )


def record(persona: Persona, attempts: list[Attempt], board: Board) -> Play:
    answers = {w.id: w.answer for w in board.words}
    limit = READERS[persona][1]
    streak = solved = 0
    for attempt in attempts:
        if streak >= limit or attempt.word not in answers:
            raise ValueError("Invalid attempt order or attempt after giving up")
        answer = answers.pop(attempt.word)
        if attempt.guess and len(attempt.guess) != len(answer):
            raise ValueError("Wrong guess length")
        if attempt.guess == answer:
            solved += 1
            streak = 0
        else:
            streak += 1
    if answers and streak < limit:
        raise ValueError("Play ended early")
    return Play(
        persona=persona, attempts=attempts, words_solved=solved, gave_up=streak == limit
    )


def play(board: Board, news: list[Article], persona: Persona, reader: Reader) -> Play:
    suggestions = reader(reading(board, news, persona))
    choices = {s.word: s for s in suggestions}
    remaining = {w.id: w for w in board.words}
    if len(suggestions) != 8 or choices.keys() != remaining.keys():
        raise ValueError("Reader must return one suggestion per clue")
    known: dict[Cell, str] = {}
    attempts = []
    streak = 0
    while remaining and streak < READERS[persona][1]:

        def rank(key: str) -> tuple[float, int]:
            return choices[key].confidence, sum(p in known for p in remaining[key].cells())

        key = max(remaining, key=rank)
        word = remaining.pop(key)
        cells = word.cells()
        guess = next(
            (
                g
                for g in choices[key].options
                if len(g) == len(cells)
                and all(known.get(p, ch) == ch for p, ch in zip(cells, g, strict=True))
            ),
            "",
        )
        attempts.append(Attempt(word=key, guess=guess))
        if guess == word.answer:
            known.update(zip(cells, guess, strict=True))
            streak = 0
        else:
            streak += 1
    return record(persona, attempts, board)


def validate(puzzle: Puzzle) -> None:
    validate_board(puzzle)
    if any(
        w.source.published_date != puzzle.news_date or contains(w.answer, w.clue)
        for w in puzzle.words
    ):
        raise ValueError("Clue leaks answer or source is off date")
    if {p.persona for p in puzzle.plays} != READERS.keys():
        raise ValueError("Expected three different readers")
    for p in puzzle.plays:
        if record(p.persona, p.attempts, puzzle) != p:
            raise ValueError("Score or stop flag disagrees with attempts")
