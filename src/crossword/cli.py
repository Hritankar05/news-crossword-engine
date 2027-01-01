"""CLI for offline exercises, live experiments and independent file checks."""

import json
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
from uuid import uuid4

import httpx
import typer
from openai import APIError, APIStatusError
from pydantic import ValidationError
from rich.console import Console

from .calls import Calls
from .demo import fixture
from .live import CREATE, connect
from .models import Puzzle
from .play import Reading, Slot
from .play import validate as check
from .runner import experiment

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


@app.command()
def demo(output: Path = typer.Option(Path("outputs/demo"), "--output")) -> None:
    """Run a deterministic fictional experiment without provider credentials."""
    with errors():
        console.print(
            "[yellow]DEMO | Fictional news and lexical guesses. Never submit these files.[/yellow]"
        )
        stats = experiment(output, date(2026, 1, 9), None, demo=True)
        console.print(f"Final plays in target: {stats['final_in_target']}/9. Outputs: {output}")


@app.command()
def probe(
    model: str | None = typer.Option(None, "--player-model"),
    creator_model: str | None = typer.Option(None, "--creator-model"),
) -> None:
    """One short, uncached request per model using a fictional story. No news quota."""
    with errors(), closing(Calls(Path("outputs/probe"), max_attempts=1)) as calls:
        _, creator, player = connect(
            calls,
            model,
            require_news=False,
            creator_model=creator_model,
        )
        trial = "probe-" + uuid4().hex
        story = fixture(date(2026, 1, 1))[0][0]
        instructions = CREATE.replace("propose 4 different", "propose 1").replace(
            "Aim for two short answers (3-5 letters) per story.", "Return one item."
        )
        item = creator.propose([story], trial, instructions)[0]
        probe_reply(calls, trial)
        view = Reading(
            persona="sports_fan",
            news=[story.source.title + "\n" + story.text],
            slots=[Slot(id="1A", clue=item.direct, length=len(item.answer))],
        )
        guesses = player.read(view, trial)
        raw = probe_reply(calls, f"{trial}-{view.persona}")
        options = json.loads(raw)["items"][0]["options"]
        if not guesses[0].options or any(
            not isinstance(option, str)
            or len(option) != view.slots[0].length
            or not re.fullmatch("[A-Za-z]+", option)
            for option in options
        ):
            raise ValueError("Cohere probe returned empty or invalid-length guesses.")
        typer.echo(f"{creator.model} and {player.model} returned valid responses.")


def probe_reply(calls: Calls, trial: str) -> str:
    finish, reply = calls.db.execute(
        "SELECT finish_reason,response FROM calls WHERE trial=? AND status='ok'",
        (trial,),
    ).fetchone()
    if finish not in ("stop", "STOP"):
        raise ValueError(f"Probe returned unexpected finish_reason={finish!r} during {trial}.")
    return json.loads(reply)


@app.command("run")
def live(
    compare_trials: int = typer.Option(1, "--compare-trials", min=1),
    model: str | None = typer.Option(None, "--player-model"),
    creator_model: str | None = typer.Option(None, "--creator-model"),
    submission: str = typer.Option(..., "--submission", help="Submission date YYYY-MM-DD"),
    output: Path | None = typer.Option(None, "--output"),
    checker: Path = typer.Option(
        Path("private/check_puzzle.py"), "--checker", help="Trusted official puzzle checker"
    ),
) -> None:
    """Train on five days, compare on three days and validate three final boards."""
    with errors():
        day = date.fromisoformat(submission)
        folder = output or Path("outputs") / f"calibrated-{day}-freemodel"
        if not checker.is_file():
            raise ValueError("Provide the official checker using --checker")
        result = experiment(
            folder,
            day,
            checker,
            compare_trials=compare_trials,
            model=model,
            creator_model=creator_model,
        )
        typer.echo(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "initial_mean",
                        "final_mean",
                        "improved",
                        "final_in_target",
                        "usage",
                    )
                },
                indent=2,
            )
        )
        typer.echo(f"Report saved to {folder / 'report.md'}")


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
