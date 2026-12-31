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
grid solver, scoring engine, original heuristic learner and exports without any API keys.
On the bundled fixture the adaptive creator scores 10 training penalty points
against a baseline of 24. Seven of nine final plays are in range. These results
test the mechanics only. Never submit demo files as news puzzles.

## Run with real news

Place the supplied, trusted checker at `private/check_puzzle.py`. Copy
`.env.example` to `.env` if needed. Fill in `WORLD_NEWS_API_KEY`,
`GEMINI_API_KEY` and `GROQ_API_KEY` locally. Existing environment variables
take precedence. Git ignores credentials, the checker and all run outputs.

```sh
# Set this once to the intended submission date. Reuse it on resume.
DAY=2027-01-01
RUN="outputs/gated-$DAY"
uv run crossword run --submission "$DAY" --output "$RUN" --checker private/check_puzzle.py
```

The command runs the entire experiment. All dates must have complete news.
Choose a fresh output directory for each new experiment and keep evaluation
days out of development. With D as the submission date, the date plan is fixed.

| Days | Purpose | Plays per day per reader |
| --- | --- | --- |
| D−11 to D−7 | Five sequential learning rounds | Two current, two proposed |
| D−6 to D−4 | Frozen comparison on unused days | Three initial, three final |
| D−3 to D−1 | Three unseen submission puzzles | One final |

Each final file passes through local validation and the supplied checker.
To review or repeat these checks without calling any provider, use

```sh
uv run crossword validate "$RUN"/final-*.json --checker private/check_puzzle.py
uv run crossword inspect "$RUN/final-1.json" --reveal
```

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

For each reader, the penalty is `max(5 - solves, 0, solves - 6)`. The gate
sums the three reader penalties per play and averages the two plays. For
example, scores of 3, 6 and 8 cost 2 + 0 + 2 = 4.

1. [World News API](https://worldnewsapi.com/) supplies dated stories. The
   engine filters duplicates and picks three short eligible stories per topic.
2. Google `gemini-3.8-flash` proposes answers, evidence and two clue variants.
   Both policies use the same daily articles and candidate pool. Evidence
   checks establish word occurrence. Review the sources for factual accuracy.
3. Groq `openai/gpt-oss-120b` plays twice per persona. The referee records
   ordered attempts and where each reader stopped.
4. Gemini sees the clues, answers, topics and both sets of traces. It explains
   the failure and proposes one or two bounded changes to topic priority,
   direct clue frequency or headline visibility. Only settings in [0.1, 0.9]
   can change. The player never receives evidence or reflection data.
5. Play the proposed board twice. Only a strictly lower mean penalty replaces
   the current policy. Ties keep the current policy. After round five the
   policy freezes. Only the three comparison dates determine improvement.

The offline demo keeps the older `learn()` heuristic. It averages signed
signals across eligible attempts, so opposing readers can cancel each other
on directness or headline visibility. Topic priority is per specialist.
Live experiments use the reflection and the scored gate instead.

One complete live run normally uses 33 news requests, 11 creator requests,
5 reflections and 123 player calls (60 training, 54 comparison, 9 final).
Retries and extra short-answer batches increase these counts. At temperature
zero repeated plays can agree. Three comparison dates give limited evidence
about future news. No live failure switches the engine to fictional data.

## Docker

Build the same locked project and run the fictional experiment without network
access. The default container runs as a non-root user. Outputs are ephemeral
unless you mount a writable directory at `/app/outputs`.

```sh
docker build -t news-crossword-engine:local .
docker run --rm --network none news-crossword-engine:local demo
```

## Read the results

Live runs write these files to the selected output directory.

| Output | Contents |
| --- | --- |
| `run.json` | Date split and model identifiers |
| `calls.sqlite3` | Private request cache including articles and model responses |
| `calls.jsonl` | Provider, model, purpose, trial, attempt, status and reported token counts. Missing usage is null. |
| `train-*-{old,new}-*.json` | Four complete games per training date |
| `improvement_log.jsonl` | Per-round solves, explanation, edits, paired penalties, decision and policies |
| `policy.json` | Last retained policy |
| `comparison.jsonl`, `compare-*.json` | Independent paired scores and traces |
| `final-1.json` … `final-3.json` | Three puzzles with sources and ordered guesses |
| `summary.json`, `report.md` | Comparison verdict, final results and limitations |

Resume by repeating the exact command. The cache identifies calls by payload,
model, provider, purpose and trial. An interrupted call without a committed
response may need to repeat. Different trials always get independent calls,
even for identical boards. Keep the cache private. Use a fresh directory after
changing prompts or experiment settings.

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
| Missing keys or a 401/403 | Check all three variables and model access. The optional probe only exercises news and Gemini and uses cached replies. |
| 402 or 429 | Temporary rate limits use Retry-After or backoff. On a daily quota stop, resume after reset with the original date and output directory. |
| Insufficient news | Check access to full English reports for each day and category. The engine will not borrow articles from another date. |
| No valid layout | Inspect candidate quality. A bounded search may fail even with eight words. Use a distinct development run when adjusting generation. |
| Repeating old results | Choose a new output directory to bypass the SQLite checkpoints. |

### Code map

- [Provider adapters](src/crossword/live.py) isolate news, Gemini and Groq requests.
- [Call handling](src/crossword/calls.py) handles retries, logging and recovery.
- [Solver](src/crossword/grid.py) places and verifies the eight words.
- [Referee](src/crossword/play.py) restricts reader access and scores play.
- [Policy](src/crossword/policy.py) selects clues and ranks candidates.
- [Reflection](src/crossword/reflection.py) prepares traces and validates edits.
- [Live experiment](src/crossword/gated.py) manages gates, comparison and finals.
- [Offline experiment](src/crossword/experiment.py) runs the heuristic demo.
