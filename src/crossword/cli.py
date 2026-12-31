"""CLI for offline exercises, live experiments and independent file checks."""

import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

import httpx
import typer
from openai import APIError, APIStatusError
from pydantic import TypeAdapter, ValidationError
from rich.console import Console

from .demo import fixture, lexical_reader
from .experiment import run, save
from .live import CATEGORIES, CREATE, connect
from .models import Article, Puzzle
from .play import validate as check

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
console = Console(highlight=False)


@app.callback()
def main() -> None:
    """Create and evaluate daily news crosswords."""


@app.command()
def version() -> None:
    """Print the installed package version."""
    from importlib.metadata import version

    print(version("news-crossword-engine"))


@contextmanager
def errors() -> Iterator[None]:
    try:
        yield
    except (APIStatusError, httpx.HTTPStatusError) as exc:
        status = exc.response.status_code
        service = exc.response.request.url.host
        hint = {
            401: "Check your API key.",
            403: "Check provider permissions.",
            402: "Check available quota.",
            429: "Rate limit reached. Resume later.",
        }.get(status, "Check the provider and request settings.")
        message = f"{service} returned HTTP {status}. {hint}"
    except (httpx.HTTPError, APIError):
        message = "Provider connection failed. Check network access and retry."
    except ValidationError as exc:
        detail = exc.errors(include_input=False)[0]
        message = f"Invalid data at {detail['loc']}: {detail['msg']}"
    except (OSError, ValueError) as exc:
        message = str(exc)
    else:
        return
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(1)


def summary(data: dict, output: Path) -> None:
    console.print(
        f"Training loss {data['training_loss']} vs baseline {data['baseline_loss']} (lower is better)"
    )
    console.print(f"Final plays in target: {data['final_in_target']}/9. Outputs: {output}")


@app.command()
def demo(output: Path = typer.Option(Path("outputs/demo"), "--output")) -> None:
    """Run a deterministic fictional experiment without provider credentials."""
    with errors():
        console.print(
            "[yellow]DEMO | Fictional news and lexical guesses. Never submit these files.[/yellow]"
        )
        stats = run(
            output,
            date(2026, 1, 9),
            "demo",
            "lexical-v1",
            fixture,
            lexical_reader,
            console.print,
        )
        summary(stats, output)


@app.command()
def probe() -> None:
    """Test both APIs on a single sports story ten days ago, outside a current run."""
    with errors():
        news, agent = connect()
        day = date.today() - timedelta(days=10)
        rows = news.fetch(day, "sports")
        article = next(
            (
                r
                for r in rows
                if r.get("title")
                and r.get("text")
                and str(r.get("publish_date", "")).startswith(str(day))
            ),
            None,
        )
        if not article:
            raise ValueError(f"No usable news on {day}. Check news access and date limits.")
        console.print(f"World News API supplied news for {day}.")
        items = agent.items(
            CREATE,
            {
                "articles": [
                    {"index": 0, "title": article["title"], "text": article["text"][:3000]}
                ]
            },
        )
        console.print(
            f"{agent.model} returned {len(items)} proposals. No experiment state saved."
        )


@app.command("run")
def live(
    submission: str = typer.Option(
        ..., "--submission", help="Planned submission day, YYYY-MM-DD"
    ),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Run five live training days and three unseen days with a frozen policy."""
    with errors():
        day = date.fromisoformat(submission)
        if day > date.today():
            raise ValueError("Choose a submission day no later than today")
        folder = output or Path("outputs") / f"live-{day}"
        news, agent = connect()

        agent.cache = folder / "requests"

        def supply(d: date):
            archive_dir = folder / "requests" / str(d)
            agent.cache = archive_dir
            archive_dir.mkdir(parents=True, exist_ok=True)
            archive = archive_dir / "articles.json"
            adapter = TypeAdapter(list[Article])
            if archive.exists():
                articles = adapter.validate_json(archive.read_text())
            else:
                articles = news.articles(d)
                save(archive, adapter.dump_json(articles).decode())
            # Bound context by selecting whole stories, never truncating a reader's article.
            selected = []
            for topic in CATEGORIES:
                group = sorted(
                    (a for a in articles if a.topic == topic), key=lambda a: len(a.text)
                )
                selected.extend(group[:3])
            pool = agent.propose(selected)
            if sum(len(c.answer) <= 5 for c in pool) < 6:
                extra = agent.propose(
                    selected,
                    CREATE
                    + "\nUse only short answers of 3 to 5 letters. Avoid these answers: "
                    + ", ".join(c.answer for c in pool),
                )
                used = {c.answer for c in pool}
                pool.extend(c for c in extra if c.answer not in used)
            return selected, pool

        stats = run(folder, day, "live", agent.model, supply, agent.read, console.print)
        summary(stats, folder)


@app.command()
def validate(
    files: list[Path] = typer.Argument(..., exists=True, dir_okay=False),
    checker: Path | None = typer.Option(
        None,
        "--checker",
        exists=True,
        dir_okay=False,
        help="Also run a trusted external check_puzzle.py",
    ),
) -> None:
    """Verify numbered grid runs, dates, persona traces and optional official checks."""
    with errors():
        for path in files:
            puzzle = Puzzle.model_validate_json(path.read_text(encoding="utf-8"))
            check(puzzle)
            if puzzle.puzzle_id not in {f"final-{n}" for n in range(1, 4)}:
                raise ValueError(f"Invalid final puzzle ID in {path}")
            typer.echo(f"Local validation passed: {path}")
            if checker is not None:
                result = subprocess.run([sys.executable, str(checker), str(path)], check=False)
                if result.returncode:
                    raise ValueError(f"External checker failed for {path}")
                typer.echo(f"External checker passed: {path}")


@app.command()
def inspect(
    file: Path = typer.Argument(..., exists=True, dir_okay=False), reveal: bool = False
) -> None:
    """Print a playable grid and numbered clues. Use --reveal for the solution."""
    with errors():
        puzzle = Puzzle.model_validate(json.loads(file.read_text()))
        check(puzzle)
        typer.echo(f"{puzzle.puzzle_id}   {puzzle.news_date}")
        starts = {(w.row, w.col): w.id[:-1] for w in puzzle.words}
        for r, line in enumerate(puzzle.grid, 1):
            cells = []
            for c, ch in enumerate(line, 1):
                value = ch if reveal else starts.get((r, c), "·")
                cells.append("██" if ch == "#" else value.center(2))
            typer.echo(" ".join(cells))
        for word in puzzle.words:
            typer.echo(f"{word.id}  {word.clue} ({len(word.answer)})")
        if reveal:
            for p in puzzle.plays:
                typer.echo(f"{p.persona}: {p.words_solved}/8, {len(p.attempts)} attempts")
