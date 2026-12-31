"""Learn only from scored attempts. Positive errors request more accessible clues."""

from collections import Counter
from statistics import mean

from pydantic import Field

from .grid import solve
from .models import READERS, Board, Candidate, Persona, Play, Record, Topic, Word, contains


def error(score: int) -> int:
    return max(0, 5 - score) - max(0, score - 6)


def loss(plays: list[Play]) -> int:
    return sum(abs(error(p.words_solved)) for p in plays)


def adjust(value: float, signal: float) -> float:
    return round(max(0.1, min(0.9, value + 0.08 * max(-2, min(2, signal)))), 3)


def initial() -> dict[Topic, float]:
    return {topic: 0.5 for topic in ("sports", "entertainment", "current_affairs", "other")}


class Policy(Record):
    direct: dict[Topic, float] = Field(default_factory=initial)
    specialty: dict[Topic, float] = Field(default_factory=initial)
    headlines: float = Field(default=0.5, ge=0.1, le=0.9)

    def build(self, pool: list[Candidate]) -> Board:
        # Distribute direct clues within each topic without introducing random draws.
        groups: Counter[Topic] = Counter()
        clues = {}
        for item in pool:
            topic = item.article.topic
            n = groups[topic]
            groups[topic] += 1
            rate = self.direct[topic]
            direct = int((n + 1) * rate + 0.5) > int(n * rate + 0.5)
            clues[item.answer] = item.direct if direct else item.indirect

        def priority(item: Candidate, chosen: list[Candidate]) -> float:
            topic = item.article.topic
            used = sum(c.article.topic == topic for c in chosen)
            repeated = any(c.article.source.url == item.article.source.url for c in chosen)
            gap = self.headlines * (len(chosen) + 1) - sum(c.headline for c in chosen)
            return (
                self.specialty[topic] * 2
                - 0.65 * used
                - 2 * repeated
                + 0.65 * (1 if item.headline else -1) * (gap - 0.5)
            )

        return solve(pool, clues, priority)


class Feedback(Record):
    errors: dict[Persona, int]
    signals: dict[Topic, list[int]]
    headline_signals: list[int]


def learn(policy: Policy, words: list[Word], plays: list[Play]) -> tuple[Policy, Feedback]:
    by_id = {w.id: w for w in words}
    errors = {p.persona: error(p.words_solved) for p in plays}
    signals: dict[Topic, list[int]] = {t: [] for t in policy.direct}
    visibility = []
    specialty = policy.specialty.copy()
    for run in plays:
        delta = errors[run.persona]
        if not delta:
            continue
        own = READERS[run.persona][0]
        specialty[own] = adjust(specialty[own], delta)
        for attempt in run.attempts:
            word = by_id[attempt.word]
            correct = attempt.guess == word.answer
            # Easy readers signal through successes, struggling ones through misses.
            if correct != (delta < 0):
                continue
            signals[word.topic].append(delta)
            if own != word.topic and contains(word.answer, word.source.title) == correct:
                visibility.append(delta)
    direct = {t: adjust(v, mean(signals[t] or [0])) for t, v in policy.direct.items()}
    updated = Policy(
        direct=direct,
        specialty=specialty,
        headlines=adjust(policy.headlines, mean(visibility or [0])),
    )
    return updated, Feedback(errors=errors, signals=signals, headline_signals=visibility)
