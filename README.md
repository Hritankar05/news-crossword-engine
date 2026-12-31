# News crossword engine

Can one daily crossword keep a sports fan, an entertainment fan and a current
affairs reader engaged? The creator targets **5 or 6 solves out of 8 for each
reader**. The same three players evaluate every puzzle.

## Try it offline

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/Hritankar05/news-crossword-engine.git
cd news-crossword-engine
uv sync --locked
uv run crossword demo
uv run crossword inspect outputs/demo/final-1.json
uv run crossword inspect outputs/demo/final-1.json --reveal
uv run crossword validate outputs/demo/final-*.json
uv run pytest -q
```

The demo uses fictional bulletins and a fixed word-overlap reader. It runs the
real grid solver, scoring engine, learning loop and exports without any API keys.
On the bundled fixture the adaptive creator scores 10 training penalty points
against a baseline of 24. Seven of nine final plays are in range. These results
test the mechanics only. Never submit demo files as news puzzles.

## Run with real news

Create a local `.env` from `.env.example`. Set `GROQ_API_KEY` from
[Groq Console](https://console.groq.com/keys) and
`WORLD_NEWS_API_KEY` from [World News API](https://worldnewsapi.com/).
The app uses the standard Groq API endpoint. Environment
variables override the file. Never commit keys or raw articles.

```sh
# Once on a fresh clone. Fill both keys using your editor.
cp -n .env.example .env
# Test both keys on one story ten days ago. This uses provider quota.
uv run crossword probe
# Use today's local date when submitting today.
uv run crossword run --submission "$(date +%F)"
```

For a submission on day D, five training puzzles cover D−8 through D−4.
The frozen creator then generates three puzzles from D−3 through D−1.
Use a date whose news is available. Keep the three evaluation dates out of
development. Use a fresh directory with `--output` for a new experiment.

### Check the three final files

Set `DAY` to the same submission date used above. If you have the supplied
checker, put it in the ignored `private/` directory. Only execute a checker you
trust. Review the article URLs and the generated `report.md` before sharing.

```sh
DAY="$(date +%F)"
RUN="outputs/live-$DAY"
uv run crossword validate "$RUN"/final-*.json
uv run crossword validate "$RUN"/final-*.json --checker private/check_puzzle.py
uv run crossword inspect "$RUN/final-1.json" --reveal
```

The local validator checks each puzzle independently. The runner schedules the
three distinct dates. The supplied checker is private and is excluded from Git
and Docker. If you only want to check the installation, use `outputs/demo`.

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
  To limit token use the runner selects the three shortest eligible stories per
  topic and passes their full text to the corresponding specialist.
- [GPT-OSS 120B on Groq](https://console.groq.com/docs/rate-limits)
  uses `openai/gpt-oss-120b` via the OpenAI-compatible SDK. A standard Groq key is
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


## Development and troubleshooting

```sh
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest -q
```

CI exercises Python 3.12 and 3.13 with mocked provider responses. No keys
are needed. The tests include an interrupted run, the three stop thresholds,
a corrupt grid, a rejected checker result and the complete live command with
simulated HTTP responses.

| Symptom | Next step |
| --- | --- |
| Missing keys or a 401/403 | Check the two variables and provider permissions, then run `crossword probe` inside the activated environment. |
| 402 or 429 | Check provider quota, wait for capacity and resume in the same output directory. |
| Insufficient news | Check access to full English reports for each day and category. The engine will not borrow articles from another date. |
| No valid layout | Inspect candidate quality. A bounded search may fail even with eight words. Use a distinct development run when adjusting generation. |
| Repeating old results | Choose a new output directory to bypass the SQLite checkpoints. |

### Code map

- [News and Groq adapters](src/crossword/live.py) collect stories and isolate provider calls.
- [Solver](src/crossword/grid.py) places and verifies the eight words.
- [Referee](src/crossword/play.py) limits reader access, filters guesses by length and crossings, and scores play.
- [Creator policy](src/crossword/policy.py) updates bounded controls.
- [Experiment](src/crossword/experiment.py) manages checkpoints, comparisons and exports.

### Resuming a busy live endpoint

Groq may return HTTP 429 when request or token limits are reached. The client backs
off and retries. Repeating the same command with the same output path reuses
downloaded articles and completed model batches in `requests/`. Keep that
folder private. A partial round has no score until all three readers finish.
