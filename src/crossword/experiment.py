"""Five sequential updates, a paired baseline, and three frozen-policy evaluations."""

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from typing import Any

from .models import READERS, Article, Board, Candidate, Puzzle, Record
from .play import Reader, play, validate
from .policy import Feedback, Policy, learn, loss
from .report import report

type Corpus = tuple[list[Article], list[Candidate]]
type Provider = Callable[[date], Corpus]


class Snapshot(Record):
    articles: list[Article]
    pool: list[Candidate]


class Round(Record):
    puzzle: Puzzle
    baseline: Puzzle
    before: Policy
    after: Policy
    feedback: Feedback

    def log(self) -> dict[str, Any]:
        old = self.before.model_dump()
        changes = {
            k: {"before": old[k], "after": v}
            for k, v in self.after.model_dump().items()
            if v != old[k]
        }
        return {
            "round": self.puzzle.puzzle_id,
            "date": self.puzzle.news_date.isoformat(),
            "scores": {p.persona: p.words_solved for p in self.puzzle.plays},
            "loss": loss(self.puzzle.plays),
            "baseline_loss": loss(self.baseline.plays),
            "feedback": self.feedback.model_dump(),
            "changes": changes,
            "decision": "update" if changes else "retain",
        }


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


def checkpoint[T: Record](
    db: sqlite3.Connection, key: str, kind: type[T], make: Callable[[], T]
) -> T:
    row = db.execute("SELECT payload FROM checkpoints WHERE name=?", (key,)).fetchone()
    if row:
        return kind.model_validate_json(row[0])
    result = make()
    with db:
        db.execute("INSERT INTO checkpoints VALUES (?,?)", (key, result.model_dump_json()))
    return result


def save(path: Path, content: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def run(
    folder: Path,
    submission: date,
    mode: str,
    model: str,
    provide: Provider,
    reader: Reader,
    progress: Callable[[str], None] = print,
) -> dict:
    days = [submission - timedelta(days=i) for i in range(8, 0, -1)]
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "mode": mode,
        "model": model,
        "submission": submission.isoformat(),
        "training": [d.isoformat() for d in days[:5]],
        "final": [d.isoformat() for d in days[5:]],
    }
    config = folder / "run.json"
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise ValueError(
            "Use a fresh output directory for another mode, model or submission date"
        )
    if not config.exists() and any(folder.iterdir()):
        raise ValueError("Choose an empty output directory")
    save(config, json.dumps(manifest, indent=2))
    rounds = []
    finals = []
    policy = Policy()

    with closing(sqlite3.connect(folder / "state.sqlite3")) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS checkpoints(name TEXT PRIMARY KEY,payload TEXT NOT NULL)"
        )

        def get_snapshot(day: date) -> Snapshot:
            articles, pool = provide(day)
            if any(a.source.published_date != day for a in articles) or any(
                c.article not in articles for c in pool
            ):
                raise ValueError(f"Snapshot contains mismatched article sources on {day}")
            return Snapshot(articles=articles, pool=pool)

        for n, day in enumerate(days, 1):
            name = f"train-{n}" if n <= 5 else f"final-{n - 5}"
            progress(f"{name}  {day}")
            data = checkpoint(db, str(day), Snapshot, partial(get_snapshot, day))

            def game(board: Board, tag: str, day: date = day, data: Snapshot = data) -> Puzzle:
                return checkpoint(
                    db, tag, Puzzle, lambda: evaluate(day, tag, board, data.articles, reader)
                )

            board = policy.build(data.pool)
            result = game(board, name)
            validate(result)
            if result.words != board.words or result.grid != board.grid:
                raise ValueError(
                    "Cached board differs from current code. Choose a new output directory."
                )
            save(folder / f"{name}.json", result.model_dump_json(indent=2))
            if n <= 5:
                original = Policy().build(data.pool)
                baseline = result if original == board else game(original, f"baseline-{n}")
                after, feedback = learn(policy, result.words, result.plays)
                step = Round(
                    puzzle=result,
                    baseline=baseline,
                    before=policy,
                    after=after,
                    feedback=feedback,
                )
                rounds.append(step)
                policy = after
                save(
                    folder / "improvement_log.jsonl",
                    "".join(json.dumps(r.log()) + "\n" for r in rounds),
                )
                save(folder / "policy.json", policy.model_dump_json(indent=2))
            else:
                finals.append(result)
            progress(
                "  "
                + "  ".join(f"{p.persona} {p.words_solved}/8" for p in result.plays)
                + f"  loss {loss(result.plays)}"
            )

    summary = {
        "mode": mode,
        "model": model,
        "training_loss": sum(loss(r.puzzle.plays) for r in rounds),
        "baseline_loss": sum(loss(r.baseline.plays) for r in rounds),
        "final_loss": sum(loss(g.plays) for g in finals),
        "final_in_target": sum(5 <= p.words_solved <= 6 for g in finals for p in g.plays),
        "final_plays": 9,
    }
    save(folder / "summary.json", json.dumps(summary, indent=2))
    save(folder / "report.md", report(summary, [r.puzzle for r in rounds], finals, policy))
    return summary
