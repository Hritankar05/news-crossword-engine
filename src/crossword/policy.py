"""Attempt-only Beta estimates and exact finite-horizon stopping costs."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from statistics import mean
from typing import Literal, NamedTuple, Self

from pydantic import Field, model_validator

from .grid import NoLayout, solve_many, validate_board
from .models import READERS, Board, Candidate, Persona, Play, Record, Word, contains

type Tier = Literal["direct", "indirect"]
TIERS: tuple[Tier, Tier] = ("direct", "indirect")
CORE = {topic for topic, _ in READERS.values()}


def error(score: int) -> int:
    return max(0, 5 - score) - max(0, score - 6)


def loss(plays: list[Play]) -> int:
    return sum(abs(error(p.words_solved)) for p in plays)


class Prediction(NamedTuple):
    score: float
    penalty: float
    early_quit: float


@lru_cache(maxsize=32768)
def _dp(ordered: tuple[float, ...], miss_limit: int) -> Prediction:
    """Each layer is the mass still playing after i attempts, keyed by solves and streak."""
    states = {(0, 0): 1.0}
    early = 0.0
    terminal = [0.0] * (len(ordered) + 1)
    for i, p in enumerate(ordered, 1):
        following: dict[tuple[int, int], float] = defaultdict(float)
        for (solved, streak), mass in states.items():
            following[solved + 1, 0] += mass * p
            miss = mass * (1 - p)
            if streak + 1 == miss_limit:
                terminal[solved] += miss
                if i < len(ordered):
                    early += miss
            else:
                following[solved, streak + 1] += miss
        states = following
    for (solved, _), mass in states.items():
        terminal[solved] += mass
    return Prediction(
        sum(s * mass for s, mass in enumerate(terminal)),
        sum(abs(error(s)) * mass for s, mass in enumerate(terminal)),
        early,
    )


def forecast(probs: list[float], miss_limit: int) -> Prediction:
    if miss_limit < 1 or any(not 0 <= p <= 1 for p in probs):
        raise ValueError("Invalid probabilities or miss limit")
    return _dp(tuple(sorted(probs, reverse=True)), miss_limit)


def expected_penalty_and_quit(probs: list[float], miss_limit: int) -> tuple[float, float]:
    result = forecast(probs, miss_limit)
    return result.penalty, result.early_quit


REGIMES = ("full_access", "headline_only", "unseen")
FILLER = frozenset(
    "DAD MOM MAN MEN DAY ONE TWO NEW OLD MAX WAY END TOP BIG SET RUN USE GET SAY "
    "RETURN THING STUFF INFANT FUNDS HEART HANDS FLOCK".split()
)


def playability_penalty(candidate: Candidate, clue_text: str) -> float:
    clue = clue_text.casefold().replace("’", "'")
    vague = any(term in clue for term in ("this ", "the small ", "first word of", "title's "))
    return (
        0.04 * (len(candidate.answer) == 3)
        + 0.08 * (candidate.answer in FILLER)
        + 0.03 * (len(clue.split()) > 16 or vague)
    )


class TierStats(Record):
    """Raw attempted examples for estimating a shared effect, without extra priors."""

    attempts: int = Field(default=0, ge=0)
    hits: int = Field(default=0, ge=0)


def pooled_delta(stats: dict[str, dict[Tier, TierStats]]) -> float:
    """Compare tiers within regimes, weighting both rates by the same observation mix."""
    total = 0
    difference = 0.0
    for group in stats.values():
        direct, indirect = group["direct"], group["indirect"]
        if not direct.attempts or not indirect.attempts:
            continue
        n = direct.attempts + indirect.attempts
        difference += n * (direct.hits / direct.attempts - indirect.hits / indirect.attempts)
        total += n
    # Weighted mean difference times total / (total + 10).
    return min(0.10, max(0.0, difference / (total + 10)))


class Counts(Record):
    alpha: float = Field(default=1.0, gt=0)
    beta: float = Field(default=1.0, gt=0)

    @property
    def probability(self) -> float:
        return self.alpha / (self.alpha + self.beta)


class Selection(NamedTuple):
    board: Board
    clue_tiers: dict[str, Tier]
    predictions: dict[Persona, Prediction]
    objective: float
    boards_searched: int

    def details(self) -> dict:
        return {
            "clue_tiers": self.clue_tiers,
            "predictions": {k: pred._asdict() for k, pred in self.predictions.items()},
            "objective": self.objective,
            "boards_searched": self.boards_searched,
        }


def regime(persona: Persona, word: Word | Candidate) -> str:
    if isinstance(word, Candidate):
        topic, visible = word.article.topic, word.headline
    else:
        topic, visible = word.topic, contains(word.answer, word.source.title)
    if READERS[persona][0] == topic:
        return "full_access"
    return "headline_only" if visible else "unseen"


MASKS = tuple(product((0, 1), repeat=8))


class Policy(Record):
    regimes: dict[str, Counts] = Field(default_factory=lambda: {k: Counts() for k in REGIMES})
    tier_stats: dict[str, dict[Tier, TierStats]] = Field(
        default_factory=lambda: {k: {t: TierStats() for t in TIERS} for k in REGIMES}
    )
    direct_delta: float = Field(default=0.0, ge=0, le=0.10)
    persona_attempts: dict[Persona, int] = Field(
        default_factory=lambda: {p: 0 for p in READERS}
    )
    persona_bias: dict[Persona, float] = Field(
        default_factory=lambda: {p: 0.0 for p in READERS}
    )

    @model_validator(mode="after")
    def check_state(self) -> Self:
        if (
            self.regimes.keys() != set(REGIMES)
            or self.tier_stats.keys() != set(REGIMES)
            or any(group.keys() != set(TIERS) for group in self.tier_stats.values())
            or self.persona_bias.keys() != READERS.keys()
            or self.persona_attempts.keys() != READERS.keys()
        ):
            raise ValueError("Incomplete policy state")
        if any(not -0.06 <= v <= 0.06 for v in self.persona_bias.values()):
            raise ValueError("Invalid persona bias")
        if any(v < 0 for v in self.persona_attempts.values()) or any(
            stat.hits > stat.attempts
            for group in self.tier_stats.values()
            for stat in group.values()
        ):
            raise ValueError("Invalid observation counts")
        return self

    def predict(self, persona: Persona, word: Word | Candidate, tier: Tier) -> float:
        base = self.regimes[regime(persona, word)].probability
        adjustment = (0.5 if tier == "direct" else -0.5) * self.direct_delta
        return min(0.95, max(0.05, base + adjustment + self.persona_bias[persona]))

    def probabilities(self) -> dict[str, float]:
        return {k: self.regimes[k].probability for k in REGIMES}

    def predictions(
        self, board: Board, clue_tiers: dict[str, Tier]
    ) -> dict[Persona, Prediction]:
        return {
            who: forecast([self.predict(who, w, clue_tiers[w.id]) for w in board.words], limit)
            for who, (_, limit) in READERS.items()
        }

    def update(
        self, board: Board, clue_tiers: dict[str, Tier], plays: list[Play]
    ) -> tuple["Policy", dict]:
        """Use the pre-round probabilities for every residual, independent of reader order."""
        from .play import record

        words = {w.id: w for w in board.words}
        if len(plays) != len(READERS) or {p.persona for p in plays} != READERS.keys():
            raise ValueError("Expected one trace per persona")
        forecasts = self.predictions(board, clue_tiers)
        successes: Counter[str] = Counter()
        misses: Counter[str] = Counter()
        bias = self.persona_bias.copy()
        attempts = self.persona_attempts.copy()
        stats = {k: group.copy() for k, group in self.tier_stats.items()}
        people = {}
        for play in plays:
            who = play.persona
            if record(who, play.attempts, board) != play:
                raise ValueError("Invalid play trace")
            residuals = []
            for attempt in play.attempts:
                word = words[attempt.word]
                tier = clue_tiers[word.id]
                hit = attempt.guess == word.answer
                key = regime(who, word)
                prev = stats[key][tier]
                stats[key][tier] = TierStats(attempts=prev.attempts + 1, hits=prev.hits + hit)
                if hit:
                    successes[key] += 1
                else:
                    misses[key] += 1
                residuals.append(int(hit) - self.predict(who, word, tier))
            change = mean(residuals)
            attempts[who] += len(residuals)
            if attempts[who] >= 12:
                bias[who] = max(-0.06, min(0.06, bias[who] + 0.08 * change))
            people[who] = {
                "predicted": forecasts[who]._asdict(),
                "score": play.words_solved,
                "penalty": abs(error(play.words_solved)),
                "attempted": len(play.attempts),
                "gave_up": play.gave_up,
                "early_quit": len(play.attempts) < 8,
                "mean_residual": change,
                "old_bias": self.persona_bias[who],
                "new_bias": bias[who],
            }
        counts = {
            k: Counts(alpha=v.alpha + successes[k], beta=v.beta + misses[k])
            for k, v in self.regimes.items()
        }
        updated = Policy(
            regimes=counts,
            tier_stats=stats,
            direct_delta=pooled_delta(stats),
            persona_attempts=attempts,
            persona_bias=bias,
        )
        changes = {
            k: {
                "old_p": self.regimes[k].probability,
                "new_p": counts[k].probability,
                "observations": successes[k] + misses[k],
                "solved": successes[k],
                "missed": misses[k],
            }
            for k in REGIMES
        }
        return updated, {
            "regimes": changes,
            "direct_delta": updated.direct_delta,
            "personas": people,
            "observations": successes.total() + misses.total(),
        }

    def build(self, pool: list[Candidate]) -> Selection:
        core = [c for c in pool if c.article.topic in CORE]
        try:
            boards = solve_many(core, max_boards=40)
        except NoLayout:
            if len(core) == len(pool):
                raise
            boards = solve_many(pool, max_boards=40)
        else:
            pool = core
        candidates = {c.answer: c for c in pool}
        table = {
            who: {c.answer: tuple(self.predict(who, c, t) for t in TIERS) for c in pool}
            for who in READERS
        }
        best = float("inf")
        for board in boards:
            topics = Counter(w.topic for w in board.words)
            deviation = sum(max(0, 2 - topics[t], topics[t] - 3) for t in CORE)
            quality = [
                tuple(playability_penalty(c, getattr(c, t)) for t in TIERS)
                for c in (candidates[w.answer] for w in board.words)
            ]
            repeated = len(board.words) - len({w.source.url for w in board.words})
            fixed = 0.4 * repeated + 1.5 * deviation
            inputs = [
                (limit, [table[who][w.answer] for w in board.words])
                for who, (_, limit) in READERS.items()
            ]
            for mask in MASKS:
                predictions = [
                    _dp(
                        tuple(
                            sorted(
                                (pair[i] for pair, i in zip(pairs, mask, strict=True)),
                                reverse=True,
                            )
                        ),
                        limit,
                    )
                    for limit, pairs in inputs
                ]
                penalties = [p.penalty for p in predictions]
                playability = sum(pair[i] for pair, i in zip(quality, mask, strict=True))
                obj = (
                    sum(penalties)
                    + 0.5 * max(penalties)
                    + 0.35 * predictions[0].early_quit
                    + 0.15 * predictions[1].early_quit
                    + fixed
                    + min(0.15, playability)
                    + 0.015 * sum(mask)
                )
                if obj < best:
                    best, layout, winning = obj, board, mask
        tiers = {w.id: TIERS[i] for w, i in zip(layout.words, winning, strict=True)}
        words = [
            Word.model_validate(
                {
                    **w.model_dump(),
                    "clue": getattr(candidates[w.answer], tiers[w.id]).rstrip(". "),
                }
            )
            for w in layout.words
        ]
        result = Board(grid=layout.grid, words=words)
        validate_board(result)
        return Selection(result, tiers, self.predictions(result, tiers), best, len(boards))
