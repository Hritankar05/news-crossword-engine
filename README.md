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

## Who gets to see what?

| Reader | Full articles | Stop after consecutive misses |
| --- | --- | --- |
| Sports fan | Sports | 3 |
| Entertainment fan | Film, music and celebrities | 4 |
| Current affairs fan | Politics, business and technology | 6 |

Every other article appears as a headline. The reader ranks up to three guesses
per clue in one fresh call per puzzle. The referee plays the most confident clue
first, breaking ties by known letters. Confirmed crossings filter later guesses.
An empty guess counts as a miss. The reader never receives the solution grid,
article-to-clue links, scores, target or another reader's guesses.

## Learning rule

The score error is positive below five, zero at five or six and negative above
six. Loss sums **absolute** errors, so a 3 and an 8 cannot cancel. Each score
nudges the reader's topic priority. Misses by struggling readers and successes
by overperforming readers also adjust clue wording by topic. Off-topic misses
on body-only answers favour more headline answers. Off-topic successes on
headline answers push the other way. Unplayed clues contribute no evidence.
Updates use a gain of 0.08, a maximum change of 0.16 and bounds of 0.1–0.9.
The policy guides placement and clue selection, so proportions are preferences.

## Live providers

- [World News API](https://worldnewsapi.com/) supplies full English articles
  filtered by publication date and category. The engine checks dates again,
  deduplicates titles and URLs, and skips missing or excessively long stories.
- [GLM 5.3 Flash on NVIDIA](https://build.nvidia.com/z-ai/glm-5-3-flash)
  uses `z-ai/glm-5.3-flash` via the OpenAI-compatible SDK. An NVIDIA key is
  sufficient for the model. The creator proposes two clue variants per answer.
  Verbatim evidence checks prove word occurrence, not factual entailment.
  Review the sources for ambiguity and factual accuracy before submission.

The live path sends article content to the configured model endpoint.
Only use content and endpoints you are allowed to use. Provider availability
and quotas vary. HTTP failures never silently enable demo mode.
