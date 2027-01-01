"""Shared online learning loop for live and fictional puzzles."""

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import date
from functools import partial
from pathlib import Path
from statistics import mean

from .models import READERS, Article, Board, Candidate, Puzzle
from .play import Reader, play, validate
from .policy import Policy, error, loss

type Corpus = tuple[list[Article], list[Candidate]]
type Provider = Callable[[date], Corpus]
type ReaderFactory = Callable[[str], Reader]


def evaluate(day: date, name: str, board: Board, news: list[Article], reader: Reader) -> Puzzle:
    result = Puzzle(
        puzzle_id=name,
        news_date=day,
        words=board.words,
        grid=board.grid,
        plays=[play(board, news, persona, reader) for persona in READERS],
    )
    validate(result)
    return result


def save(path: Path, content: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def scores(game: Puzzle) -> dict:
    return {p.persona: p.words_solved for p in game.plays}


def stats(games: list[Puzzle]) -> dict:
    return {
        "solves": [scores(g) for g in games],
        "penalties": [{p.persona: abs(error(p.words_solved)) for p in g.plays} for g in games],
        "mean_penalty": mean(loss(g.plays) for g in games),
        "hit_rate": mean(int(5 <= p.words_solved <= 6) for g in games for p in g.plays),
    }


def trials(
    folder: Path,
    day: date,
    label: str,
    board: Board,
    articles: list[Article],
    reader_for: ReaderFactory,
    count: int,
) -> list[Puzzle]:
    games = []
    for i in range(1, count + 1):
        name = f"{label}-{i}" if count > 1 else label
        game = evaluate(day, name, board, articles, reader_for(name))
        path = folder / f"{name}.json"
        if path.exists() and Puzzle.model_validate_json(path.read_text()) != game:
            raise ValueError(f"Replay mismatch for {name}. Use a fresh output directory.")
        save(path, game.model_dump_json(indent=2))
        games.append(game)
        print(name, scores(game), flush=True)
    return games


def write_log(folder: Path, entries: list[dict], name: str) -> bool:
    """Preserve later checkpoints on replay. Return whether entries are current."""
    path = folder / name
    if path.exists():
        previous = [json.loads(line) for line in path.read_text().splitlines()]
        if previous[: len(entries)] != entries[: len(previous)]:
            raise ValueError(f"Replay mismatch for {name}. Use a fresh output directory.")
        if len(previous) >= len(entries):
            return len(previous) == len(entries)
    save(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in entries))
    return True


def run_days(
    folder: Path,
    days: list[date],
    plan: dict,
    provide: Provider,
    reader_for: ReaderFactory,
    checker: Path | None = None,
    usage_report: Callable[[], dict] = dict,
) -> dict:
    """Make five updates, then compare and play finals with the frozen policy."""
    original = policy = Policy()
    log: list[dict] = []
    comparisons: list[dict] = []
    finals = []
    final_details = []
    for i, day in enumerate(days):
        print(f"Day {i + 1}/11 · {day}", flush=True)
        articles, pool = provide(day)
        play_board = partial(trials, folder, day, articles=articles, reader_for=reader_for)
        selection = policy.build(pool)
        if i < 5:
            game = play_board(f"train-{i + 1}", selection.board, count=1)[0]
            before = policy
            policy, diff = policy.update(selection.board, selection.clue_tiers, game.plays)
            log.append(
                {
                    "round": i + 1,
                    "date": str(day),
                    "scores": scores(game),
                    "loss": loss(game.plays),
                    "policy_before": before.model_dump(),
                    "policy_after": policy.model_dump(),
                    "pool_size": len(pool),
                    **selection.details(),
                    **diff,
                }
            )
            if write_log(folder, log, "improvement_log.jsonl"):
                save(folder / "policy.json", policy.model_dump_json(indent=2))
        elif i < 8:
            label = f"compare-{i - 4}"
            baseline = original.build(pool)
            n = plan["compare_trials"]
            initial = play_board(label + "-initial", baseline.board, count=n)
            final = play_board(label + "-final", selection.board, count=n)
            comparisons.append(
                {
                    "date": str(day),
                    "initial": {**stats(initial), **baseline.details()},
                    "final": {**stats(final), **selection.details()},
                }
            )
            write_log(folder, comparisons, "comparison.jsonl")
        else:
            label = f"final-{i - 7}"
            game = play_board(label, selection.board, count=1)[0]
            validate(game)
            if (
                checker is not None
                and subprocess.run(
                    [sys.executable, str(checker), str(folder / f"{label}.json")]
                ).returncode
            ):
                raise ValueError(f"Official validation failed for {label}")
            finals.append(game)
            final_details.append({"date": str(day), **selection.details()})
    initial_loss = mean(c["initial"]["mean_penalty"] for c in comparisons)
    final_loss = mean(c["final"]["mean_penalty"] for c in comparisons)
    usage = usage_report()
    if "seed" in plan:
        usage.pop("FreeModel")  # Historical token counts belong to the source run.
    result = {
        "plan": plan,
        "initial_mean": initial_loss,
        "final_mean": final_loss,
        "improved": final_loss < initial_loss,
        "initial_hit_rate": mean(c["initial"]["hit_rate"] for c in comparisons),
        "final_hit_rate": mean(c["final"]["hit_rate"] for c in comparisons),
        "probabilities": {
            "initial": original.probabilities(),
            "final": policy.probabilities(),
        },
        "direct_delta": policy.direct_delta,
        "persona_bias": policy.persona_bias,
        "training": [
            {"round": row["round"], "date": row["date"], "personas": row["personas"]}
            for row in log
        ],
        "comparison": comparisons,
        "usage": usage,
        "final_boards": final_details,
        "final_scores": [scores(g) for g in finals],
        "final_in_target": sum(5 <= p.words_solved <= 6 for g in finals for p in g.plays),
    }
    save(folder / "summary.json", json.dumps(result, indent=2))
    save(folder / "report.md", review(result))
    return result


def review(result: dict) -> str:
    plan = result["plan"]
    lines = [
        "# News crossword experiment",
        "",
        f"Creator `{plan['creator']}` · Fixed reader `{plan['player']}`",
        "",
        "Five days of attempted clues update Beta counts. Each board is selected by expected "
        "penalty and early stopping risk. Predictions assume independent answers in descending "
        "probability order. Actual play uses model confidence and confirmed crossings.",
        "",
        "## Access probabilities before tier and persona offsets",
        "",
        "| Access regime | Round 0 | Round 5 |",
        "|---|---:|---:|",
    ]
    for key, p in result["probabilities"]["initial"].items():
        lines.append(f"| {key} | {p} | {result['probabilities']['final'][key]} |")
    lines.extend(
        [
            "",
            f"Round 5 direct clue advantage: {result['direct_delta']:.4f}.",
            "",
            "## Training",
            "",
            "| Round | Reader | Predicted solves | Actual | Expected penalty | Actual penalty | Early quit risk | Stopped early |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in result["training"]:
        for who, data in row["personas"].items():
            pred = data["predicted"]
            lines.append(
                f"| {row['round']} | {who} | {pred['score']:.3f} | {data['score']} | "
                f"{pred['penalty']:.3f} | {data['penalty']} | {pred['early_quit']:.1%} | {data['early_quit']} |"
            )
    lines.extend(
        [
            "",
            "## Independent comparison",
            "",
            f"Three dates with {plan['compare_trials']} trial(s) per policy and date. Lower mean "
            "summed penalty is better. Hit rate measures persona plays with five or six solves.",
            "",
            "| Policy | Mean penalty | Hit rate |",
            "|---|---:|---:|",
            f"| Initial | {result['initial_mean']:.4f} | {result['initial_hit_rate']:.2%} |",
            f"| Learned | {result['final_mean']:.4f} | {result['final_hit_rate']:.2%} |",
            "",
            "Mean penalty improved." if result["improved"] else "Mean penalty did not improve.",
            "",
            f"Three final puzzles had {result['final_in_target']}/9 plays in range.",
            "",
        ]
    )
    if not result["usage"]:
        return "\n".join(
            lines + ["Offline demo using fictional stories and a lexical reader.", ""]
        )
    lines.extend(
        [
            "## Provider usage",
            "",
            "| Provider | Attempts | Successes | Retries | Input | Output | Thinking | Total |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    if "seed" in plan:
        lines.append(f"| FreeModel ({plan['creator']}, cached) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |")
    for name, data in result["usage"].items():
        fields = (
            "attempts",
            "successful",
            "retries",
            "input_tokens",
            "output_tokens",
            "thoughts_tokens",
            "total_tokens",
        )
        counts = " | ".join(str(data[k]) if data[k] is not None else "unknown" for k in fields)
        lines.append(f"| {name} ({data['model']}) | {counts} |")
    lines.extend(
        ["", "Token totals include reported usage only. Missing counts are unknown.", ""]
    )
    return "\n".join(lines)
