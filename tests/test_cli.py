from typer.testing import CliRunner

from crossword.cli import app


def test_help():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "crosswords" in result.output
