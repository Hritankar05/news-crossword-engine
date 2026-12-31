# News crossword engine

Can one daily crossword keep a sports fan, an entertainment fan and a current
affairs reader engaged? The creator targets **5 or 6 solves out of 8 for each
reader**. The same three players evaluate every puzzle.

## Run the demo in under a minute

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run crossword demo
uv run crossword inspect outputs/demo/final-1.json
uv run crossword inspect outputs/demo/final-1.json --reveal
uv run crossword validate outputs/demo/final-*.json
uv run pytest -q
```

The demo uses fictional bulletins and a fixed word-overlap reader. It runs the
real grid solver, scoring engine, learning loop and exports without any API keys.
The three demo files are test data. Never submit them as news puzzles.

## Run with real news

Configuration goes in a local `.env` based on `.env.example`. Never commit
API keys, raw articles or private assessment files.

```sh
# Once on a fresh clone. Fill both keys using your editor.
cp -n .env.example .env
# Use today's local date when submitting today.
uv run crossword run --submission "$(date +%F)"
```

For a submission on day D, five training puzzles cover D−8 through D−4.
The frozen creator then generates three puzzles from D−3 through D−1.
Use a date whose news is available. Keep the three evaluation dates out of
development. Use a fresh directory with `--output` for a new experiment.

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

## Docker

Build the same locked project and run the fictional experiment without network
access. The default container runs as a non-root user. Outputs are ephemeral
unless you mount a writable directory at `/app/outputs`.

```sh
docker build -t news-crossword-engine:local .
docker run --rm --network none news-crossword-engine:local demo
```

## Read the results

Each run writes to `outputs/demo/` or `outputs/live-YYYY-MM-DD/` by default.
The results include a small review you can read before opening individual files.

| Output | Contents |
| --- | --- |
| `report.md` | Method, scores, learned settings and limitations |
| `summary.json` | Training and baseline loss, final loss and plays in range |
| `improvement_log.jsonl` | Five entries with scores, signed signals and before/after values |
| `policy.json` | Final frozen controls |
| `train-1.json` … `train-5.json` | Practice puzzles with ordered guesses |
| `final-1.json` … `final-3.json` | Evaluation puzzles, sources and play histories |
| `run.json`, `state.sqlite3` | Date plan and private local checkpoints including article text |

For each training day the fixed creator uses the same news, proposed answers and
clue variants. It retains the starting controls. If both creators produce the
same board, they share the same evaluation. Baseline plays never drive updates.
The final three days are scored once with the learned controls.

Run the same command again after an interruption. Completed snapshots and games
are read from SQLite. An incomplete game may repeat provider calls. For a fresh
run after changing code or prompts, use a new `--output outputs/experiment-2`.
