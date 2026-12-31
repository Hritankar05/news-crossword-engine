"""Paired policy trials with a fixed player and disjoint evaluation dates."""

import json
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from statistics import mean

from .calls import Calls
from .experiment import evaluate, save
from .live import CATEGORIES, CREATE, GEMINI, MODEL, Gemini, GroqModel, News, connect
from .models import Article, Board, Candidate, Puzzle
from .play import validate
from .policy import Policy, error, loss


def scores(game: Puzzle) -> dict:
    return {p.persona: p.words_solved for p in game.plays}


def stats(games: list[Puzzle]) -> dict:
    return {
        "solves": [scores(g) for g in games],
        "penalties": [{p.persona: abs(error(p.words_solved)) for p in g.plays} for g in games],
        "mean_penalty": mean(loss(g.plays) for g in games),
    }


def make_pool(news: News, creator: Gemini, day: date) -> tuple[list[Article], list[Candidate]]:
    if day >= date.today():
        raise ValueError(f"News for {day} is incomplete. Resume after that day ends.")
    stories = news.articles(day)
    selected = []
    for topic in CATEGORIES:
        group = sorted((a for a in stories if a.topic == topic), key=lambda a: len(a.text))
        selected.extend(group[:3])
    pool = creator.propose(selected, str(day))
    for attempt in range(2):
        try:
            Policy().build(pool)
            break
        except ValueError:
            if attempt:
                raise
            used = {c.answer for c in pool}
            extra = creator.propose(
                selected,
                f"{day}-short",
                CREATE + " Choose only 3–5 letter answers. Exclude " + ", ".join(sorted(used)),
            )
            pool.extend(c for c in extra if c.answer not in used)
    return selected, pool


def trials(
    folder: Path,
    day: date,
    label: str,
    board: Board,
    articles: list[Article],
    player: GroqModel,
    count: int,
) -> list[Puzzle]:
    games = []
    for i in range(1, count + 1):
        name = f"{label}-{i}" if count > 1 else label
        game = evaluate(day, name, board, articles, partial(player.read, trial=name))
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


@contextmanager
def exclusive_run(folder: Path) -> Iterator[None]:
    # A separate SQLite lock releases on process exit, even after a crash.
    path = folder.resolve()
    with closing(
        sqlite3.connect(path.with_name(path.name + ".runner.sqlite3"), timeout=0)
    ) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError(f"Cannot lock {folder}. Check for another active run.") from exc
        yield


def experiment(folder: Path, submission: date, checker: Path) -> dict:
    days = [submission - timedelta(days=n) for n in range(11, 0, -1)]
    plan = {
        "version": 2,
        "submission": str(submission),
        "creator": GEMINI,
        "player": MODEL,
        "training": list(map(str, days[:5])),
        "comparison": list(map(str, days[5:8])),
        "final": list(map(str, days[8:])),
    }
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive_run(folder):
        return run_days(folder, days, plan, checker)


def run_days(folder: Path, days: list[date], plan: dict, checker: Path) -> dict:
    manifest = folder / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("Run configuration mismatch. Choose a fresh output directory.")
    elif any(folder.iterdir()):
        raise ValueError("Choose an empty run directory.")
    else:
        save(manifest, json.dumps(plan, indent=2))
    with closing(Calls(folder)) as calls:
        news, creator, player = connect(calls)
        original = policy = Policy()
        log: list[dict] = []
        comparisons: list[dict] = []
        finals = []
        for i, day in enumerate(days):
            print(f"Day {i + 1}/11 · {day}", flush=True)
            articles, pool = make_pool(news, creator, day)
            play_board = partial(trials, folder, day, articles=articles, player=player)
            board = policy.build(pool)
            if i < 5:
                label = f"train-{i + 1}"
                old = play_board(label + "-old", board, count=2)
                proposal = creator.reflect(label, policy, old)
                proposed = proposal.apply(policy)
                new_board = proposed.build(pool)
                new = play_board(label + "-new", new_board, count=2)
                before, after = stats(old), stats(new)
                accepted = after["mean_penalty"] < before["mean_penalty"]
                decision = "accepted" if accepted else "rejected"
                log.append(
                    {
                        "round": i + 1,
                        "date": str(day),
                        "scores": scores(old[0]),
                        "old": before,
                        "new": after,
                        "proposal": proposal.model_dump(),
                        "policy_before": policy.model_dump(),
                        "board_changed": board != new_board,
                        "decision": decision,
                    }
                )
                if accepted:
                    policy = proposed
                log[-1]["policy_after"] = policy.model_dump()
                if write_log(folder, log, "improvement_log.jsonl"):
                    save(folder / "policy.json", policy.model_dump_json(indent=2))
                print(
                    f"Gate {before['mean_penalty']} → {after['mean_penalty']} · {decision}",
                    flush=True,
                )
            elif i < 8:
                label = f"compare-{i - 4}"
                initial = play_board(label + "-initial", original.build(pool), count=3)
                final = play_board(label + "-final", board, count=3)
                comparisons.append(
                    {"date": str(day), "initial": stats(initial), "final": stats(final)}
                )
                write_log(folder, comparisons, "comparison.jsonl")
            else:
                label = f"final-{i - 7}"
                game = play_board(label, board, count=1)[0]
                validate(game)
                if subprocess.run(
                    [sys.executable, str(checker), str(folder / f"{label}.json")]
                ).returncode:
                    raise ValueError(f"Official validation failed for {label}")
                finals.append(game)
        initial_loss = mean(c["initial"]["mean_penalty"] for c in comparisons)
        final_loss = mean(c["final"]["mean_penalty"] for c in comparisons)
        result = {
            "initial_mean": initial_loss,
            "final_mean": final_loss,
            "improved": final_loss < initial_loss,
            "accepted": sum(e["decision"] == "accepted" for e in log),
            "final_scores": [scores(g) for g in finals],
            "final_in_target": sum(5 <= p.words_solved <= 6 for g in finals for p in g.plays),
        }
        save(folder / "summary.json", json.dumps(result, indent=2))
        save(folder / "report.md", review(log, result))
        return result


def review(log: list[dict], result: dict) -> str:
    verdict = "improved" if result["improved"] else "showed no improvement"
    changes = "\n".join(
        f"- Round {e['round']} · {e['decision']} ({e['old']['mean_penalty']} → {e['new']['mean_penalty']}). "
        + ", ".join(
            f"{c['setting']} {c['topic'] or ''} to {c['value']}"
            for c in e["proposal"]["changes"]
        )
        for e in log
    )
    return f"""# Daily crossword experiment

Gemini 3.8 Flash drafted two clues per grounded answer and reviewed both current-policy
plays. Python searched for connected layouts and scored each reader's distance from
five or six solves. A fixed Groq GPT-OSS 120B reader saw specialist articles, other
headlines and clues. Sharing the candidate pool controls for changes in daily news.
I chose bounded policy edits over free-form prompt rewriting to make decisions reproducible.

## Learning decisions

Each score averages two plays of a board, summing the three reader penalties per play.
Only strict reductions passed.

{changes}

## Independent comparison

Across three fresh dates with three plays per policy per date, the final policy
{verdict}. Mean penalty went from {result["initial_mean"]:.3f} to {result["final_mean"]:.3f}.
The three separate submission puzzles had {result["final_in_target"]}/9 plays in range.

The player pre-ranks guesses. It filters guesses using confirmed crossings and
cannot rethink an earlier clue. Repeated calls at zero temperature may agree.
Three comparison dates give limited evidence about future puzzles.
"""
