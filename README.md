# News crossword engine

Build a connected 9×9 crossword from one day's news. The creator learns to aim for **5 or 6 solves out of 8** for each of three readers with different interests. The player stays fixed.

[Play the first puzzle](#quickstart) · [Read the experiment report](submission/report.md) · [Inspect the five updates](submission/improvement_log.jsonl)

## Architecture

```text
World News API → FreeModel creator → 3-regime Beta learner + multi-board optimizer → Cohere player
                                          ↑          exact stopping DP                 │
                                          └──────── attempted clues, rounds 1–5 ────────┘
```

- FreeModel (`claude-haiku-5.5`) proposes answers, evidence and two clues per answer. Local checks require verbatim support and reject clues that reveal the answer.
- Each reader gets all headlines, full articles in their specialty, and the clues with answer lengths. Cohere (`command-a-03-2025`) ranks guesses once per reader per board. Only confirmed answers supply crossing letters. Sports, entertainment and current affairs readers stop after 3, 4 and 6 consecutive misses respectively.
- Three Beta(1,1) estimates track solves with full access, headline access or an unseen answer. Only attempted clues count. The learner also estimates a nonnegative direct-clue advantage and small reader offsets.
- For up to 40 layouts and all 256 clue combinations per layout, dynamic programming computes expected penalty and early stopping risk under an independent, easiest-first model. Selection also favors balanced topics, distinct stories and clear wording.

## Quickstart

Use Python 3.12+ and [uv](https://docs.astral.sh/uv/). From the repository root on macOS or Linux, run the demo and inspect a submitted puzzle without keys.

```sh
uv sync --locked
source .venv/bin/activate
crossword demo
crossword inspect submission/final-1.json
```

The demo uses fictional stories and a lexical reader with the same training and evaluation loop. See `outputs/demo/report.md`. Add `--reveal` to the inspect command for the solution.

### Live experiment

Place the assignment's checker at `private/check_puzzle.py`. Copy the template once with `cp -n .env.example .env` and fill in `WORLD_NEWS_API_KEY`, `FREEMODEL_IN_API_KEY` and `COHERE_API_KEY`. Both commands below use live services. The probe sends one fictional example to each model.

```sh
crossword probe
crossword run --submission 2027-01-01 --compare-trials 1 --output outputs/review-2027-01-01 --checker private/check_puzzle.py
```

The run trains on Dec 21–25, 2026, freezes the fifth update, compares both policies on Dec 26–28 and checks three final puzzles for Dec 29–31. Repeat the command to resume. Choose a fresh output directory for a different configuration. A fresh run needs historical news access and normally uses 33 creator batches and 42 player calls before retries.

### Validation

```sh
crossword validate submission/final-1.json submission/final-2.json submission/final-3.json
python private/check_puzzle.py submission/final-1.json submission/final-2.json submission/final-3.json
```

The first command works with the public repository alone. The second requires the separately supplied checker. Run `pytest` for offline tests, including mocked provider calls.

## Submitted results · calibrated-v2

Penalty is the distance from 5–6 solves, summed across the three readers and averaged over days. Hit rate is the share of reader plays in that range.

| Dec 26–28 comparison | Mean penalty ↓ | Hit rate ↑ |
|---|---:|---:|
| Initial | 1.33 | 55.6% (5/9) |
| Learned | 0.00 | 100.0% (9/9) |

| Separate final puzzles | Sports | Entertainment | Current affairs | Official checker |
|---|---:|---:|---:|---|
| [Dec 29](submission/final-1.json) | 5 | 5 | 4 | Pass |
| [Dec 30](submission/final-2.json) | 5 | 5 | 4 | Pass |
| [Dec 31](submission/final-3.json) | 4 | 5 | 3 | Pass |

**3/3 puzzles passed validation.** Only 5/9 final plays reached the target. Current affairs fell short on all three days. Each policy had one trial per comparison date, so the comparison is a small sample.

The submitted run reused cached news and creator responses and recorded 42 fresh player results in 43 attempts. Live results can vary. The [summary](submission/summary.json) and [frozen policy](submission/policy.json) record this run. The optional `scripts/backtest_cached.py` replays a prior local archive, which is excluded from the public repository.

## Source map

| File in [src/crossword](src/crossword/) | Responsibility |
|---|---|
| `__init__.py` | Package description |
| `cli.py` | Demo, probe, run, inspect and validate commands |
| `runner.py` | Date plan, article batches, run lock and input selection |
| `experiment.py` | Training, paired comparisons, final checks and reports |
| `live.py` | World News, FreeModel and Cohere adapters and response parsing |
| `calls.py` | Request cache, pacing, retries and usage accounting |
| `models.py` | Data contracts, source grounding and clue leak checks |
| `grid.py` | Bounded layout search and grid validation |
| `policy.py` | Beta updates, stopping probabilities and joint board and clue selection |
| `play.py` | Reader visibility, crossing letters, stopping and scoring |
| `demo.py` | Fictional news and deterministic offline guesses |
