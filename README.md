# Self-improving news crossword

The creator uses one day’s news to build a connected 9×9 crossword. It learns from three readers’ attempts, aiming for **5 or 6 solves out of 8 per reader**.

[Final puzzles and results](submission/) · [Five-round improvement log](submission/improvement_log.jsonl) · [Experiment report](submission/report.md)

## Try it without API keys

From the repository root, use Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run crossword inspect submission/final-1.json
uv run crossword demo
```

Add `--reveal` to see the solution. The demo runs the same learning loop on fictional news and writes `outputs/demo/report.md`.

## Run on real news

Place the supplied checker at `private/check_puzzle.py`. Copy `.env.example` to `.env` and add your World News API, FreeModel and Cohere keys. Both the optional `uv run crossword probe` and the live run use API quota.

```sh
uv run crossword run --submission 2027-01-01 --compare-trials 1 --output outputs/review --checker private/check_puzzle.py
```

This runs five training rounds, three comparison days and three final puzzles. Repeat to resume. Use a fresh output directory when changing the submission date.

### Validate the submitted puzzles

```sh
uv run python private/check_puzzle.py submission/final-1.json submission/final-2.json submission/final-3.json
```

## How the creator learns

1. FreeModel (`claude-haiku-5.5`) proposes answers with supporting quotes and two clues each. Python verifies the answers against the articles and builds connected grids.
2. The fixed Cohere player (`command-a-03-2025`) sees the clues, all headlines and full articles in the reader’s specialty. It receives no answer key or previous plays. Sports, entertainment and current affairs readers stop after 3, 4 and 6 consecutive misses respectively.
3. The [policy](src/crossword/policy.py) learns from attempted clues only. It tracks solve rates for full articles, headline-visible answers and answers hidden in other articles. It evaluates 256 clue combinations per grid across up to 40 grids, accounting for difficulty and early stopping.

## Results · December 2026

Training used Dec 21–25. On Dec 26–28, each policy used the same daily candidate pool and one play per reader. Penalty is the distance from 5–6 solves, summed across readers and averaged over days.

| Comparison | Mean penalty | Plays in range |
|---|---:|---:|
| Initial | 1.33 | 5/9 (55.6%) |
| Learned | 0.00 | 9/9 (100%) |

| Final puzzle | Sports | Entertainment | Current affairs |
|---|---:|---:|---:|
| [Dec 29](submission/final-1.json) | 5 | 5 | 4 |
| [Dec 30](submission/final-2.json) | 5 | 5 | 4 |
| [Dec 31](submission/final-3.json) | 4 | 5 | 3 |

All three files passed the official checker. **5/9 final plays reached the target.** Current affairs fell short each day. The policy was frozen after round five. An earlier offline evaluation had already used the final dates, so these results are not a blind test.
