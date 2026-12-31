"""Command-line entry point."""

import typer

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


@app.callback()
def main() -> None:
    """Create and evaluate daily news crosswords."""


@app.command()
def version() -> None:
    """Print the installed package version."""
    from importlib.metadata import version

    print(version("news-crossword-engine"))
