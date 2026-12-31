"""A compact, data-derived report. No generated claims about unobserved outcomes."""

from .models import Puzzle
from .policy import Policy, loss


def report(summary: dict, training: list[Puzzle], finals: list[Puzzle], policy: Policy) -> str:
    demo = summary["mode"] == "demo"
    title = "Offline exercise · fictional data" if demo else "News crossword experiment"
    model = summary["model"]
    base = summary["baseline_loss"]
    adaptive = summary["training_loss"]
    comparison = (
        "equal to" if base == adaptive else ("lower than" if adaptive < base else "higher than")
    )
    rows = []
    for game in training + finals:
        scores = " | ".join(str(p.words_solved) for p in game.plays)
        rows.append(f"| {game.puzzle_id} | {game.news_date} | {scores} | {loss(game.plays)} |")
    table = "\n".join(rows)
    settings = []
    for topic in ("sports", "entertainment", "current_affairs"):
        settings.append(
            f"{topic.replace('_', ' ')} {policy.direct[topic]:.0%} / {policy.specialty[topic]:.0%}"
        )
    scope = (
        "Fictional news and a lexical reader exercise the pipeline. These scores say nothing about live model quality."
        if demo
        else "Publication dates and answer evidence are checked in code. Human review is still needed for clue quality."
    )
    return f"""# {title}

**Reader model** · {model}. {scope}

## Design

A bounded search places eight connected words. Free-form grid generation can
introduce unlisted words. A second scan verifies every run. The creator selects
between two clues for each grounded answer. Five games offer too few observations
to justify model fine-tuning, so a bounded controller adjusts clue directness,
topic priority and headline visibility from gameplay alone.

| Puzzle | Day | Sports | Entertainment | Affairs | Loss |
| --- | --- | ---: | ---: | ---: | ---: |
{table}

## Results

Total training loss was **{adaptive}**, {comparison} the fixed creator's **{base}** on
the same five daily candidate pools. Lower is better. Each word outside the
5–6 band adds one penalty point. The frozen creator reached
the target in **{summary["final_in_target"]} of 9** unseen-day plays, with total loss {summary["final_loss"]}.

Each control started at 50%. Final directness / topic priority settings were
{", ".join(settings)}. The headline preference ended at {policy.headlines:.0%}.
These settings guide selection. Actual proportions depend on the grid.

## Limits

A reader ranks guesses in one pass. Confirmed letters can rule guesses out,
but the reader never reconsiders a clue from scratch or remembers past games.
Real players may revisit words, bring outside knowledge or stop out of boredom.
News difficulty varies by day. Five paired comparisons cannot establish a
lasting improvement.
"""
