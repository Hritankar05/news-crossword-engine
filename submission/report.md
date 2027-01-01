# News crossword experiment

Creator `claude-haiku-5.5` · Fixed reader `command-a-03-2025`

Five days of attempted clues update Beta counts. Each board is selected by expected penalty and early stopping risk. Predictions assume independent answers in descending probability order. Actual play uses model confidence and confirmed crossings.

## Access probabilities before tier and persona offsets

| Access regime | Round 0 | Round 5 |
|---|---:|---:|
| full_access | 0.5 | 0.9285714285714286 |
| headline_only | 0.5 | 0.9722222222222222 |
| unseen | 0.5 | 0.21739130434782608 |

Round 5 direct clue advantage: 0.0785.

## Training

| Round | Reader | Predicted solves | Actual | Expected penalty | Actual penalty | Early quit risk | Stopped early |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | sports_fan | 3.379 | 6 | 1.844 | 0 | 36.7% | False |
| 1 | entertainment_fan | 3.781 | 5 | 1.441 | 0 | 15.6% | False |
| 1 | current_affairs_fan | 3.980 | 8 | 1.242 | 2 | 2.3% | False |
| 2 | sports_fan | 6.320 | 6 | 0.694 | 0 | 1.9% | False |
| 2 | entertainment_fan | 5.317 | 3 | 0.602 | 2 | 4.5% | True |
| 2 | current_affairs_fan | 6.214 | 5 | 0.601 | 0 | 0.0% | False |
| 3 | sports_fan | 5.666 | 4 | 0.366 | 1 | 4.0% | True |
| 3 | entertainment_fan | 6.115 | 7 | 0.463 | 1 | 0.1% | False |
| 3 | current_affairs_fan | 5.585 | 5 | 0.358 | 0 | 0.0% | False |
| 4 | sports_fan | 5.981 | 6 | 0.412 | 0 | 0.9% | False |
| 4 | entertainment_fan | 4.900 | 4 | 0.500 | 1 | 2.3% | False |
| 4 | current_affairs_fan | 6.102 | 6 | 0.418 | 0 | 0.0% | False |
| 5 | sports_fan | 5.301 | 6 | 0.289 | 0 | 4.9% | False |
| 5 | entertainment_fan | 5.297 | 5 | 0.282 | 0 | 0.4% | False |
| 5 | current_affairs_fan | 6.061 | 5 | 0.343 | 0 | 0.0% | False |

## Independent comparison

Three dates with 1 trial(s) per policy and date. Lower mean summed penalty is better. Hit rate measures persona plays with five or six solves.

| Policy | Mean penalty | Hit rate |
|---|---:|---:|
| Initial | 1.3333 | 55.56% |
| Learned | 0.0000 | 100.00% |

Mean penalty improved.

Three separately checked final puzzles had 5/9 plays in range.

## Provider usage

| Provider | Attempts | Successes | Retries | Input | Output | Thinking | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| FreeModel (claude-haiku-5.5, cached) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cohere (command-a-03-2025) | 43 | 42 | 1 | 68969 | 8537 | unknown | 77506 |

Token totals include reported usage only. Missing counts are unknown.
