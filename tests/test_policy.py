"""Independent oracles for finite-horizon risk, learning and joint tier selection."""

from collections import Counter
from itertools import product
from math import prod

import pytest

from crossword.models import READERS, Attempt
from crossword.play import record
from crossword.policy import (
    CORE,
    TIERS,
    Policy,
    TierStats,
    expected_penalty_and_quit,
    forecast,
    playability_penalty,
    pooled_delta,
    regime,
)


@pytest.mark.parametrize("limit", [3, 4, 6])
def test_forecast_matches_all_256_sequences(limit):
    probs = [0.31, 0.73, 0.17, 0.45, 0.87, 0.56, 0.33, 0.83]
    mass = expected = penalty = early = 0.0
    for path in product((0, 1), repeat=8):
        weight = prod(
            p if hit else 1 - p
            for hit, p in zip(path, sorted(probs, reverse=True), strict=True)
        )
        mass += weight
        solved = streak = 0
        for i, hit in enumerate(path, 1):
            solved += hit
            streak = 0 if hit else streak + 1
            if streak == limit:
                if i < 8:
                    early += weight
                break
        expected += weight * solved
        penalty += weight * (max(0, 5 - solved) + max(0, solved - 6))
    assert mass == pytest.approx(1)
    assert forecast(probs, limit) == pytest.approx((expected, penalty, early))
    assert expected_penalty_and_quit(probs, limit) == pytest.approx((penalty, early))


def test_miss_cliff_and_last_attempt():
    assert expected_penalty_and_quit([1.0] * 4 + [0.0] * 4, 3) == (1, 1)
    assert expected_penalty_and_quit([1.0] * 4 + [0.0] * 4, 4) == (1, 0)
    assert expected_penalty_and_quit([1.0] * 5 + [0.0] * 3, 3) == (0, 0)
    assert expected_penalty_and_quit([1] * 8, 3) == (2, 0)
    assert expected_penalty_and_quit([0] * 8, 3) == (5, 1)
    assert forecast([0.5] * 8, 3).early_quit > forecast([0.5] * 8, 4).early_quit


def test_update_uses_only_observed_clues_and_pre_round_residuals(pool):
    old = Policy()
    board, tiers, *_ = old.build(pool)
    assert set(old.probabilities().values()) == {0.5}
    plays = []
    for who, n in zip(READERS, [3, 8, 8], strict=True):
        attempts = [
            Attempt(
                word=w.id,
                guess=w.answer
                if who == "current_affairs_fan" or (who == "entertainment_fan" and i < 4)
                else "",
            )
            for i, w in enumerate(board.words[:n])
        ]
        plays.append(record(who, attempts, board))
    new, diff = old.update(board, tiers, plays)
    assert new == old.update(board, tiers, list(reversed(plays)))[0]
    assert diff["observations"] == 19
    assert diff["personas"]["sports_fan"]["early_quit"]
    assert diff["personas"]["entertainment_fan"]["gave_up"]
    assert not diff["personas"]["entertainment_fan"]["early_quit"]
    assert new.persona_bias == pytest.approx(dict.fromkeys(READERS, 0.0))
    assert sum(b.alpha - 1 for b in new.regimes.values()) == 12
    assert sum(b.beta - 1 for b in new.regimes.values()) == 7
    assert len(diff["regimes"]) == 3
    for key, delta in diff["regimes"].items():
        assert delta["old_p"] == 0.5
        assert delta["new_p"] == (1 + delta["solved"]) / (2 + delta["observations"])
        assert new.regimes[key].probability == delta["new_p"]
    assert Policy.model_validate_json(new.model_dump_json()) == new
    assert new.persona_attempts == dict(zip(READERS, [3, 8, 8], strict=True))
    assert sum(s.attempts for group in new.tier_stats.values() for s in group.values()) == 19
    new, diff = new.update(board, tiers, plays)
    assert new.persona_bias["sports_fan"] == 0
    assert new.persona_bias["current_affairs_fan"] == pytest.approx(
        0.08 * diff["personas"]["current_affairs_fan"]["mean_residual"]
    )
    for _ in range(10):
        new, _ = new.update(board, tiers, plays)
    assert new.persona_bias["sports_fan"] == -0.06
    assert new.persona_bias["current_affairs_fan"] == 0.06


def test_optimizer_finds_minimum_of_all_masks(monkeypatch, pool):
    from crossword.grid import solve_many

    boards = solve_many(pool, max_boards=2)
    monkeypatch.setattr("crossword.policy.solve_many", lambda *_args, **_kwargs: boards)
    policy = Policy(direct_delta=0.08)
    by_answer = {c.answer: c for c in pool}
    selection = policy.build(pool)
    costs = []
    for b in boards:
        for mask in product(TIERS, repeat=8):
            forecasts = policy.predictions(
                b, {w.id: t for w, t in zip(b.words, mask, strict=True)}
            )
            penalties = [x.penalty for x in forecasts.values()]
            topics = Counter(w.topic for w in b.words)
            quality = sum(
                playability_penalty(by_answer[w.answer], getattr(by_answer[w.answer], t))
                for w, t in zip(b.words, mask, strict=True)
            )
            costs.append(
                sum(penalties)
                + 0.5 * max(penalties)
                + 0.35 * forecasts["sports_fan"].early_quit
                + 0.15 * forecasts["entertainment_fan"].early_quit
                + 0.4 * (8 - len({w.source.url for w in b.words}))
                + 1.5 * sum(max(0, 2 - topics[t], topics[t] - 3) for t in CORE)
                + min(0.15, quality)
                + 0.015 * mask.count("indirect")
            )
    assert selection.objective == pytest.approx(min(costs))
    for w in selection.board.words:
        assert w.clue == getattr(by_answer[w.answer], selection.clue_tiers[w.id])


def test_tier_effect_uses_only_matched_regimes():
    stats = Policy().tier_stats
    stats["unseen"]["direct"] = TierStats(attempts=100, hits=100)
    assert pooled_delta(stats) == 0
    stats["headline_only"]["direct"] = TierStats(attempts=5, hits=3)
    stats["headline_only"]["indirect"] = TierStats(attempts=5, hits=2)
    assert pooled_delta(stats) == pytest.approx(0.1)
    stats["full_access"]["direct"] = TierStats(attempts=3, hits=2)
    stats["full_access"]["indirect"] = TierStats(attempts=6, hits=4)
    assert pooled_delta(stats) == pytest.approx(2 / 29)
    stats["headline_only"]["indirect"] = TierStats(attempts=5, hits=5)
    assert pooled_delta(stats) == 0
    stats["headline_only"]["indirect"] = TierStats(attempts=5, hits=0)
    assert pooled_delta(stats) == 0.1


def test_access_and_monotone_probabilities(pool):
    item = pool[0]
    hidden = item.model_copy(
        update={
            "article": item.article.model_copy(
                update={
                    "source": item.article.source.model_copy(update={"title": "Another story"})
                }
            )
        }
    )
    assert regime("sports_fan", item) == regime("sports_fan", hidden) == "full_access"
    assert regime("entertainment_fan", item) == "headline_only"
    assert regime("entertainment_fan", hidden) == "unseen"
    for delta in (0, 0.04, 0.1):
        policy = Policy(direct_delta=delta)
        for who in READERS:
            for c in (*pool, hidden):
                assert policy.predict(who, c, "direct") == pytest.approx(0.5 + delta / 2)
                assert policy.predict(who, c, "indirect") == pytest.approx(0.5 - delta / 2)
    with pytest.raises(ValueError):
        Policy(direct_delta=-0.01)


def test_core_balance_and_fallback(pool):
    other = pool[0].model_copy(
        update={"article": pool[0].article.model_copy(update={"topic": "other"})}
    )
    selected = Policy().build([other, *pool[1:]])
    counts = Counter(w.topic for w in selected.board.words)
    assert counts.keys() == CORE and sorted(counts.values()) == [2, 3, 3]
    answers = {w.answer for w in selected.board.words}
    sparse = [c for c in pool if c.answer in answers]
    sparse[0] = sparse[0].model_copy(
        update={"article": sparse[0].article.model_copy(update={"topic": "other"})}
    )
    assert sum(w.topic == "other" for w in Policy().build(sparse).board.words) == 1


def test_playability_and_polish(pool):
    assert playability_penalty(
        pool[0].model_copy(update={"answer": "DAD"}), "This parent"
    ) == pytest.approx(0.15)
    assert playability_penalty(pool[0], "news " * 17) == 0.03
    assert playability_penalty(pool[0], "news " * 16) == 0
    clean = [
        c.model_copy(update={"direct": "A clean hint."}) for c in pool if len(c.answer) > 3
    ]
    choice = Policy().build(clean)
    assert set(choice.clue_tiers.values()) == {"direct"}
    assert all(w.clue == "A clean hint" for w in choice.board.words)
    vague = [
        c.model_copy(update={"direct": "First word of a movie."})
        if c.answer == choice.board.words[0].answer
        else c
        for c in clean
        if c.answer in {w.answer for w in choice.board.words}
    ]
    result = Policy().build(vague)
    assert Counter(result.clue_tiers.values()) == {"direct": 7, "indirect": 1}
