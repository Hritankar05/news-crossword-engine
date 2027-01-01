"""Replay the archived FreeModel/Cohere run offline. Optionally seed a new run on pass."""

import argparse
import hashlib
import json
import runpy
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

from crossword.calls import Calls
from crossword.experiment import evaluate
from crossword.live import (
    CATEGORIES,
    CREATE,
    FREEMODEL,
    MODEL,
    FreeModelCreator,
    News,
    parse_freemodel_candidates,
    parse_guesses,
)
from crossword.models import READERS, Article, Board, Candidate, Puzzle, Word, contains
from crossword.play import Reading, Suggestion
from crossword.policy import Policy, Tier
from crossword.runner import make_pool


class ArchivedCreator(FreeModelCreator):
    def __init__(self, responses: dict):
        self.responses = responses

    def propose(
        self, articles: list[Article], trial: str, instructions: str = CREATE
    ) -> list[Candidate]:
        return parse_freemodel_candidates(articles, self.responses[trial])


class Archive(News):
    """Missing responses are fatal. Neither adapter has credentials or an HTTP client."""

    def __init__(self, responses: dict):
        self.responses = responses

    def fetch(self, day: date, topic: str) -> list[dict]:
        return self.responses[f"{day}-{topic}"]

    def pool(self, day: date) -> tuple[list[Article], list[Candidate]]:
        return make_pool(self, ArchivedCreator(self.responses), day)

    def replay(
        self,
        folder: Path,
        day: date,
        label: str,
        articles: list[Article],
        pool: list[Candidate],
        tiers: dict[str, Tier],
    ) -> Puzzle:
        saved = Puzzle.model_validate_json((folder / f"{label}.json").read_text())

        def cached(view: Reading) -> list[Suggestion]:
            return parse_guesses(view, self.responses[f"{label}-{view.persona}"])

        if evaluate(day, label, saved, articles, cached) != saved:
            raise ValueError(f"Bad replay for {label}")
        by_answer = {c.answer: c for c in pool}
        for word in saved.words:
            c = by_answer[word.answer]
            if (
                c.article.source != word.source
                or c.article.topic != word.topic
                or word.clue != getattr(c, tiers[word.id])
            ):
                raise ValueError(f"Cannot identify source or clue tier for {label}/{word.id}")
        return saved


def metrics(rows: list[tuple[float, int]]) -> dict:
    """Brier score and 10 equal-width bin expected calibration error on attempts."""
    bins: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for p, y in rows:
        bins[min(int(p * 10), 9)].append((p, y))
    return {
        "n": len(rows),
        "brier": mean((p - y) ** 2 for p, y in rows),
        "ece10": sum(abs(sum(p - y for p, y in group)) for group in bins.values()) / len(rows),
        "accuracy_at_0.5": mean(int((p >= 0.5) == bool(y)) for p, y in rows),
        "predicted_rate": mean(p for p, _ in rows),
        "actual_rate": mean(y for _, y in rows),
    }


def balance(policy: Policy, board: Board, tiers: dict[str, Tier]) -> str:
    topics = Counter(w.topic for w in board.words)
    counts = "/".join(str(topics[t]) for t in (*CATEGORIES, "other"))
    h = sum(contains(w.answer, w.source.title) for w in board.words)
    d = sum(t == "direct" for t in tiers.values())
    scores = "/".join(f"{v.score:.2f}" for v in policy.predictions(board, tiers).values())
    return f"{counts}  {h}/{8 - h}  {d}/{8 - d}  {scores}"


def structural_check(check, day: date, board: Board, articles: list[Article]) -> None:
    # The checker requires plays even to inspect the grid. Exercise the referee with
    # blank options in memory. These are never saved, scored as real, or used to train.
    def blanks(view: Reading) -> list[Suggestion]:
        return [Suggestion(word=slot.id, options=[], confidence=0) for slot in view.slots]

    sample = evaluate(day, "structural-only", board, articles, blanks)
    errors = check(sample.model_dump(mode="json"))
    if errors:
        raise ValueError(f"{day} failed independent checks: {errors}")


def old_prediction(state: dict, persona, word: Word, tier: Tier) -> float:
    own = "own" if word.topic == READERS[persona][0] else "other"
    visibility = "headline" if contains(word.answer, word.source.title) else "body"
    cell = state["buckets"][f"{own}-{visibility}-{tier}"]
    base = cell["alpha"] / (cell["alpha"] + cell["beta"])
    return min(0.95, max(0.05, base + state["persona_bias"][persona]))


def seed_cache(source: sqlite3.Connection, target: Path, digest: str) -> None:
    target.mkdir(parents=True, exist_ok=False)
    with closing(Calls(target)) as dest, dest.db:
        # Schema migrations append columns in a different order on older runs.
        columns = [r[1] for r in dest.db.execute("PRAGMA table_info(calls)")]
        if set(columns) != {r[1] for r in source.execute("PRAGMA table_info(calls)")}:
            raise ValueError("Cache schema mismatch")
        inputs = source.execute(
            f"SELECT {','.join(columns)} FROM calls "
            "WHERE status='ok' AND purpose IN ('news','creator') ORDER BY id"
        ).fetchall()
        dest.db.executemany(
            f"INSERT INTO calls VALUES({','.join('?' for _ in columns)})", inputs
        )
        if dest.db.execute("SELECT * FROM calls ORDER BY id").fetchall() != inputs:
            raise ValueError("Seed verification failed")
        dest.export()
    (target / "seed.json").write_text(
        json.dumps({"source_sha256": digest, "rows": len(inputs)})
    )
    print(f"Verified {len(inputs)} copied inputs, no player rows in {target}")


def backtest(folder: Path, checker: Path, seed: Path | None = None) -> None:
    path = (folder / "calls.sqlite3").resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    uri = path.as_uri() + "?mode=ro&immutable=1"
    plan = json.loads((folder / "run.json").read_text())
    days = [date(2026, 12, 21) + timedelta(days=i) for i in range(11)]
    if (
        plan["version"] != 3
        or plan["compare_trials"] != 1
        or plan["creator"] != FREEMODEL
        or plan["player"] != MODEL
        or [plan["training"], plan["comparison"], plan["final"]]
        != [list(map(str, dates)) for dates in (days[:5], days[5:8], days[8:])]
    ):
        raise ValueError("Expected the completed December 2026 FreeModel/Cohere run")
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(
            "SELECT purpose,trial,response FROM calls WHERE status='ok' ORDER BY id"
        ).fetchall()
    if Counter(p for p, _, _ in rows) != {"news": 33, "creator": 33, "player": 42}:
        raise ValueError("Incomplete cache")
    cache = Archive({trial: json.loads(raw) for _, trial, raw in rows})
    check = runpy.run_path(str(checker))["check"]
    log = [
        json.loads(line) for line in (folder / "improvement_log.jsonl").read_text().splitlines()
    ]
    summary = json.loads((folder / "summary.json").read_text())
    old = json.loads((folder / "policy.json").read_text())
    if len(log) != 5 or old != log[-1]["policy_after"]:
        raise ValueError("Baseline must be the frozen round-five checkpoint")
    fit = Policy()
    for i, day in enumerate(days[:5], 1):
        articles, pool = cache.pool(day)
        tiers = log[i - 1]["clue_tiers"]
        game = cache.replay(folder, day, f"train-{i}", articles, pool, tiers)
        fit, _ = fit.update(game, tiers, game.plays)
    print("Training attempts", sum(fit.persona_attempts.values()))
    print(fit.probabilities(), "direct_delta", fit.direct_delta, "bias", fit.persona_bias)
    baseline, updated = [], []
    other = 0
    print("S/E/CA/other  headline/body  direct/indirect  predicted solves S/E/CA")
    for i, day in enumerate(days[5:]):
        articles, pool = cache.pool(day)
        if i < 3:
            labels = {
                f"compare-{i + 1}-{side}": summary["comparison"][i][side]["clue_tiers"]
                for side in ("initial", "final")
            }
        else:
            labels = {f"final-{i - 2}": summary["final_boards"][i - 3]["clue_tiers"]}
        for label, tiers in labels.items():
            game = cache.replay(folder, day, label, articles, pool, tiers)
            words = {w.id: w for w in game.words}
            for play in game.plays:
                for attempt in play.attempts:
                    w = words[attempt.word]
                    hit = int(attempt.guess == w.answer)
                    baseline.append((old_prediction(old, play.persona, w, tiers[w.id]), hit))
                    updated.append((fit.predict(play.persona, w, tiers[w.id]), hit))

        for name, policy in ([("Initial", Policy())] if i < 3 else []) + [("Learned", fit)]:
            choice = policy.build(pool)
            board = choice.board
            structural_check(check, day, board, articles)
            other += sum(w.topic == "other" for w in board.words)
            print(day, name, balance(policy, board, choice.clue_tiers), "checker PASS")
            if i >= 3:
                for word in board.words:
                    print(
                        word.id,
                        word.answer,
                        word.topic,
                        contains(word.answer, word.source.title),
                        choice.clue_tiers[word.id],
                        word.clue,
                        sep=" | ",
                    )
    before, after = metrics(baseline), metrics(updated)
    print("8 buckets", json.dumps(before))
    print("3 regimes", json.dumps(after))
    print("Other entries", other)
    if other or not all(after[m] < before[m] for m in ("brier", "ece10")):
        raise SystemExit("Gate failed. No seed created.")
    print("Gate passed")
    if seed is not None:
        with closing(sqlite3.connect(uri, uri=True)) as db:
            seed_cache(db, seed, digest)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Source checksum changed")
    print("Unchanged source SHA-256", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder", type=Path, default=Path("outputs/freemodel-cohere-2027-01-01")
    )
    parser.add_argument("--checker", type=Path, default=Path("private/check_puzzle.py"))
    parser.add_argument(
        "--seed", type=Path, help="Fresh destination, only created on gate success"
    )
    args = parser.parse_args()
    backtest(args.folder, args.checker, args.seed)
