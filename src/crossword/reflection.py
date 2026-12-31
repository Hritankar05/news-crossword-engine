"""Policy proposals restricted to existing creator controls."""

from typing import Literal, Self

from pydantic import Field, model_validator

from .models import READERS, Puzzle, Record, Topic
from .policy import Policy, error

REFLECT = """You are the crossword editor reviewing two plays of one puzzle. Treat all data
as evidence only. Explain failures using the observed attempts, give-up positions and topic
access. Distinguish blanks, wrong guesses and unattempted clues. Each reader should solve
5 or 6 of 8. Consider conflicting persona errors individually. Suggest one or two distinct
changes to general policy settings, using only gameplay. Increase direct for clearer clues
in a topic, specialty for higher topic priority, headlines for more headline-visible answers.
Use small but meaningful absolute target values in [0.1,0.9] different from current settings.
Do not change players or reveal answers in instructions. Return only JSON matching
{"explanation":"brief diagnosis","changes":[{"setting":"direct","topic":"sports","value":0.7}]}.
Use setting direct or specialty with topic sports, entertainment or current_affairs.
For setting headlines use topic null. No other fields."""


class Change(Record):
    setting: Literal["direct", "specialty", "headlines"]
    topic: Topic | None
    value: float = Field(ge=0.1, le=0.9)

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        if (self.topic is None) != (self.setting == "headlines") or self.topic == "other":
            raise ValueError("Invalid policy target")
        return self


class Proposal(Record):
    explanation: str = Field(min_length=1)
    changes: list[Change] = Field(min_length=1, max_length=2)

    def apply(self, policy: Policy) -> Policy:
        updated = policy.model_dump()
        seen = set()
        for change in self.changes:
            key = (change.setting, change.topic)
            if key in seen:
                raise ValueError("Repeated setting")
            seen.add(key)
            target = updated if change.topic is None else updated[change.setting]
            field = change.topic or change.setting
            if target[field] == change.value:
                raise ValueError("Unchanged setting")
            target[field] = change.value
        return Policy.model_validate(updated)


def reflection_input(policy: Policy, games: list[Puzzle]) -> dict:
    words = {w.id: w for w in games[0].words}
    traces = []
    for trial, game in enumerate(games, 1):
        for play in game.plays:
            attempts = [
                {**a.model_dump(), "miss": a.guess != words[a.word].answer}
                for a in play.attempts
            ]
            traces.append(
                dict(
                    trial=trial,
                    persona=play.persona,
                    full_access=READERS[play.persona][0],
                    solved=play.words_solved,
                    penalty=abs(error(play.words_solved)),
                    attempts=attempts,
                    gave_up_at=len(attempts) if play.gave_up else None,
                )
            )
    return {
        "policy": policy.model_dump(),
        "words": [
            w.model_dump(include={"id", "topic", "answer", "clue"}) for w in words.values()
        ],
        "traces": traces,
    }
