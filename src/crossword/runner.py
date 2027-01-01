"""Five online updates, paired held-out evaluation and three checked final puzzles."""

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date, timedelta
from functools import partial
from pathlib import Path

from .calls import Calls, InvalidOutput
from .demo import fixture, lexical_reader
from .experiment import run_days, save
from .live import (
    CATEGORIES,
    FreeModelCreator,
    News,
    connect,
    player_model,
    selected_creator,
)
from .models import Article, Candidate


def make_pool(
    news: News,
    creator: FreeModelCreator,
    day: date,
) -> tuple[list[Article], list[Candidate]]:
    if day >= date.today():
        raise ValueError(f"News for {day} is incomplete. Resume after that day ends.")
    stories = news.articles(day)
    batches = {}
    for topic in CATEGORIES:
        group = [a for a in stories if a.topic == topic and 200 <= len(a.text) <= 12000]
        preferred = [a for a in group if 500 <= len(a.text) <= 4000]
        eligible = preferred if len(preferred) >= 3 else group
        if len(eligible) < 3:
            raise ValueError(f"Insufficient articles on {day} for {topic}")
        batches[topic] = sorted(eligible, key=lambda a: abs(len(a.text) - 1500))[:3]
    selected = [article for batch in batches.values() for article in batch]
    candidates: dict[str, Candidate] = {}
    for topic, batch in batches.items():
        # Parsing resolves batch-local indices to source articles before the merge.
        for candidate in creator.propose(batch, f"{day}-creator-{topic}"):
            candidates.setdefault(candidate.answer, candidate)
    pool = list(candidates.values())
    if len(pool) < 8:
        raise InvalidOutput(
            f"Fewer than eight distinct candidates across the topic batches for {day}"
        )
    # Use the same verified article topic for the board and the reader's access mask.
    verified = {c.article.source.url: c.article for c in pool}
    return [
        verified.get(a.source.url, a.model_copy(update={"topic": "other"})) for a in selected
    ], pool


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


def experiment(
    folder: Path,
    submission: date,
    checker: Path | None,
    *,
    compare_trials: int = 1,
    model: str | None = None,
    demo: bool = False,
    creator_model: str | None = None,
) -> dict:
    if compare_trials < 1:
        raise ValueError("compare_trials must be positive")
    days = [submission - timedelta(days=n) for n in range(11, 0, -1)]
    if not demo and checker is None:
        raise ValueError("Live runs require the official checker")
    plan = {
        "version": 4,
        "compare_trials": compare_trials,
        "submission": str(submission),
        "creator": "fictional fixtures" if demo else selected_creator(creator_model),
        "creator_provider": "demo" if demo else "freemodel",
        "player": "lexical reader" if demo else player_model(model),
        "training": list(map(str, days[:5])),
        "comparison": list(map(str, days[5:8])),
        "final": list(map(str, days[8:])),
    }
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive_run(folder):
        try:
            return start(folder, days, plan, checker)
        except sqlite3.IntegrityError as exc:
            raise ValueError(str(exc)) from exc


def guard_seeded_run(db: sqlite3.Connection, extra_trial: str | None = None) -> None:
    """Calls records each attempt before sending. Block cache misses and excess retries."""
    # A single explicitly named recovery attempt can replace a transport failure.
    db.create_function(
        "attempt_limit", 1, lambda trial: 43 if extra_trial and trial == extra_trial else 42
    )
    db.execute("""
        CREATE TEMP TRIGGER seeded_budget BEFORE INSERT ON calls
        BEGIN
          SELECT CASE
            WHEN NEW.provider != 'Cohere' OR NEW.purpose != 'player'
              THEN RAISE(ABORT, 'Missing cached input. Seeded runs cannot fetch news or candidates.')
            WHEN (SELECT count(*) FROM calls WHERE purpose='player') >= attempt_limit(NEW.trial)
              THEN RAISE(ABORT, 'Seeded run reached its budget of 42 Cohere requests plus any approved recovery.')
          END;
        END
    """)


def start(folder: Path, days: list[date], plan: dict, checker: Path | None) -> dict:
    seed = folder / "seed.json"
    if seed.exists():
        if plan["compare_trials"] != 1 or plan.get("creator_provider") != "freemodel":
            raise ValueError("Seeded runs require FreeModel cache and one comparison trial")
        plan["seed"] = json.loads(seed.read_text())
    manifest = folder / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("Run configuration mismatch. Choose a fresh output directory.")
    elif seed.exists():
        if {p.name for p in folder.iterdir()} != {"seed.json", "calls.sqlite3", "calls.jsonl"}:
            raise ValueError("Expected a fresh seeded cache")
        save(manifest, json.dumps(plan, indent=2))
    elif any(folder.iterdir()):
        raise ValueError("Choose an empty run directory.")
    else:
        save(manifest, json.dumps(plan, indent=2))
    if plan["creator_provider"] == "demo":
        return run_days(folder, days, plan, fixture, lambda _: lexical_reader)
    with closing(Calls(folder)) as calls:
        if seed.exists():
            guard_seeded_run(calls.db, os.environ.get("CROSSWORD_EXTRA_PLAYER_TRIAL"))
        news, creator, player = connect(
            calls,
            plan["player"],
            creator_model=plan["creator"],
        )
        # Validate all request keys and parsed pools before spending any player calls.
        cached = {day: make_pool(news, creator, day) for day in days} if seed.exists() else {}
        return run_days(
            folder,
            days,
            plan,
            cached.__getitem__ if cached else partial(make_pool, news, creator),
            lambda trial: partial(player.read, trial=trial),
            checker,
            calls.breakdown,
        )
