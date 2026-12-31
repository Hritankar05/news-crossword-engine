"""Public export contracts and private, source-backed creator inputs."""

import re
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

type Topic = Literal["sports", "entertainment", "current_affairs", "other"]
type Persona = Literal["sports_fan", "entertainment_fan", "current_affairs_fan"]
type Direction = Literal["across", "down"]
type Answer = Annotated[str, Field(pattern=r"^[A-Z]{3,9}$")]
type Cell = tuple[int, int]
type Text = Annotated[str, Field(min_length=1)]
READERS: dict[Persona, tuple[Topic, int]] = {
    "sports_fan": ("sports", 3),
    "entertainment_fan": ("entertainment", 4),
    "current_affairs_fan": ("current_affairs", 6),
}


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Source(Record):
    title: Text
    url: HttpUrl
    published_date: date


class Article(Record):
    source: Source
    topic: Topic
    text: Text


def contains(answer: str, text: str) -> bool:
    return bool(re.search(r"\b" + re.escape(answer) + r"\b", text, re.I))


def reveals(answer: str, clue: str) -> bool:
    """The submission checker also catches answers spanning adjacent words."""
    letters = re.sub("[^a-z]", "", clue.lower())
    return answer.lower() in letters


class Candidate(Record):
    article: Article
    answer: Answer
    evidence: Text
    direct: Text
    indirect: Text

    @property
    def headline(self) -> bool:
        return contains(self.answer, self.article.source.title)

    @model_validator(mode="after")
    def grounded(self):
        corpus = self.article.source.title + " " + self.article.text
        if self.evidence.lower() not in corpus.lower() or not contains(
            self.answer, self.evidence
        ):
            raise ValueError("Missing verbatim evidence containing the answer")
        if any(reveals(self.answer, c) for c in (self.direct, self.indirect)):
            raise ValueError("Answer appears in clue")
        return self


class Word(Record):
    id: str = Field(pattern=r"^[1-8][AD]$")
    direction: Direction
    row: int = Field(ge=1, le=9)
    col: int = Field(ge=1, le=9)
    answer: Answer
    clue: Text
    topic: Topic
    source: Source

    def cells(self) -> list[Cell]:
        return [
            (
                self.row - 1 + i * (self.direction == "down"),
                self.col - 1 + i * (self.direction == "across"),
            )
            for i in range(len(self.answer))
        ]


class Board(Record):
    grid: list[Annotated[str, Field(pattern=r"^[A-Z#]{9}$")]] = Field(
        min_length=9, max_length=9
    )
    words: list[Word] = Field(min_length=8, max_length=8)


class Attempt(Record):
    word: str
    guess: str = Field(pattern=r"^([A-Z]{3,9})?$")


class Play(Record):
    persona: Persona
    attempts: list[Attempt] = Field(min_length=1, max_length=8)
    gave_up: bool
    words_solved: int = Field(ge=0, le=8)


class Puzzle(Board):
    puzzle_id: Text
    news_date: date
    plays: list[Play] = Field(min_length=3, max_length=3)
