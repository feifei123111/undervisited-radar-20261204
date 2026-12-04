[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/feifei123111/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/feifei123111/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

Offline Python 3.13 program (`main.py`, standard library only) that reads
one Roblox snapshot and writes a ranked shortlist of the games it expects
to pass 100,000 visits within the next 30 days.

## Running it

The grader runs one test case at a time: it mounts the snapshot at
`/input/<id>.in` and reads the answer from `/output/<id>.out`. Run with no
arguments for that mode. For local testing:

```sh
python3 main.py <input-dir> <output-dir>   # every *.in in the directory
python3 main.py case.in case.out           # a single case
cat case.in | python3 main.py /no/such/dir # one snapshot on stdin
```

The answer is `{"ranked": [...]}`: at most 10 eligible game ids
(visits < 25,000), likeliest first; an empty list is a valid answer.

## Design

A breakout needs visits + 30 days of visits ≥ 100,000, so the daily
series has to *keep growing*, not just spike once. Two decisions:

**1. What kind of week is it?** The median normalised daily-growth slope
of the big established games (visits ≥ 25,000) reveals the week: about
−0.023 in a week where nothing breaks out, near −0.01 in a quiet week,
near 0 in a normal week, near +0.026 in a viral week. Below the gate
(−0.018) the answer is an empty list — the only way to pass a
no-breakout week. The week type also sets the list length: 3 in a quiet
week (only 2–4 breakouts exist, and each extra pick dilutes the DCG
score), 5 in a normal week, 10 in a viral week (11–18 breakouts, so a
full list is cheap).

**2. Which games?** Each game gets a score that multiplies small factors,
so every signal has to agree:

- steady exponential growth: least-squares slope of the 14 daily counts,
  normalised by their mean, peaking near 0.16/day;
- no acceleration: second-half slope minus first-half slope near 0
  (accelerating games are mostly launches and spikes);
- last-3-days mean 2–4× the previous 11 days, last day 1.0–1.5× the
  last-3 mean (a last day below 0.8× means the spike already faded);
- no dominant day (biggest day under 25% of the 14-day total);
- quality: favorites/visits ratio and session length;
- age: games older than 60 days never broke out in the practice set
  (0 of 872 eligible) and are rejected; under 10 days the history is
  thin and the score is discounted;
- scale and a sustained-growth projection: daily visits compounding at
  the fitted slope (capped) for 30 days must plausibly reach 100,000.
- new launches (age ≤ 4, at most 4 nonzero days) are scored on a
  separate branch — their slope is meaningless with so little history —
  using only favorites ratio, session length and scale. They are lottery
  tickets that only fill the bottom of a viral-week list.

Deterministic: no randomness, ties break by game id. Runs in ~0.01 s per
case, far inside the 2 s cap.

## Practice results (official checker, bar 0.4)

| case | week | DCG score | result |
|------|------|-----------|--------|
| ex1  | example | 1.000 | pass |
| p01  | quiet (2 breakouts) | 0.235 | fail |
| p02  | normal (2 breakouts) | 0.339 | fail |
| p03  | quiet (3 breakouts) | 0.469 | pass |
| p04  | normal (5 breakouts) | 0.699 | pass |
| p05  | normal (4 breakouts) | 0.553 | pass |
| p06  | normal (7 breakouts) | 0.519 | pass |
| p07  | viral (15 breakouts) | 0.619 | pass |
| p08  | viral (14 breakouts) | 0.779 | pass |
| p09  | viral (16 breakouts) | 0.578 | pass |
| p10  | no breakout | 1.000 | pass |
| p11  | no breakout | 1.000 | pass |
| p12  | no breakout | 1.000 | pass |

**11 of 13 pass, total DCG 8.79 / 13.** The two misses are both
two-breakout weeks where one breakout is a new launch with a falling
daily series and the other a low-slope game — neither ranks first on any
signal the snapshot carries, so they are accepted as misses rather than
chased by overfitting the practice set.

## Iterations

- **v1** — multiplicative score with slope peak, accel, ratio, spike,
  favorites, session and age terms; week gate and adaptive list length.
  10/13 pass, DCG 7.38.
- **v2** — softened the favorites/session floors (a low value discounts
  instead of vetoing), relaxed the acceleration penalty for short
  series (the 7-day example), tuned the slope peak/width and the score
  floor. 11/13 pass, DCG 8.53; ex1 fixed.
- **v3** — discounted steady growers younger than 10 days and added the
  sustained-growth projection factor. 11/13 pass, DCG 8.79; p01
  improved from 0.000 to 0.235 (its second breakout now ranks third).
  p01/p02 remain misses for the reason above, and no further tuning
  moved them without hurting the other cases.
