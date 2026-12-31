# Daily news crossword

## Acceptance criteria

1. From one UTC publication day, build one 9×9 grid with eight distinct
   A–Z entries, each 3–9 letters. Every maximal run of at least two letters
   is an entry. Crossings form one component. Number starts in reading order,
   sharing a number for an across and down start. Export one-based coordinates.
2. Retain a title, article URL and matching publication day for each clue.
   Reject candidates without supporting text. Block accidental answer reveals.
3. Give all three readers the same clues. Each gets all headlines and full
   stories in their specialty only. No solution, source mapping, target score,
   creator state or prior game reaches the player. Only confirmed guesses fill
   crossings. One attempt per clue, including blanks. Stop immediately at
   3, 4 or 6 consecutive misses for sports, entertainment or current affairs.
4. Train in one command on five distinct days. After each game, update the
   creator using attempted clues and scores. Record scores, loss, evidence and
   parameter changes. Do not count unplayed words as misses.
5. Freeze the fifth update and evaluate on three other days including the
   day before submission. Export final-1 through final-3 with complete traces.
   Run an independent structural check before writing and use the supplied
   external checker separately before submission.
6. Compare against the initial creator using the same candidate pool and fixed
   player. A score of 5 or 6 has zero penalty. Report deviations honestly.

## Reproducibility and limits

Use an offline, fictional fixture to test the pipeline without credentials.
Keep live runs separate. Store intermediate results locally for audit and
recovery. Do not use the fixture as evidence about real-world performance.
Treat news as untrusted input. Fail visibly on an exhausted search, unavailable
news or provider errors. Never fabricate a source or substitute synthetic data.
