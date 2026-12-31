# News crossword engine

Can one daily crossword keep a sports fan, an entertainment fan and a current
affairs reader engaged? The creator targets **5 or 6 solves out of 8 for each
reader**. The same three players evaluate every puzzle.

## Development

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run crossword --help
uv run pytest
```

Configuration goes in a local `.env` based on `.env.example`. Never commit
API keys, raw articles or private assessment files.

See the [acceptance criteria](specs/001-news-crossword/spec.md) for the
puzzle rules, reader constraints and evaluation protocol.

## Grid construction

The creator proposes answers with verbatim evidence and two clue variants.
Python indexes candidate letters, tries ranked crossing positions and backtracks
when a placement blocks completion. A separate scan reconstructs all horizontal
and vertical runs and checks numbering, spelling and connectivity. Try
`uv run pytest tests/test_grid.py -q` for a focused check.
