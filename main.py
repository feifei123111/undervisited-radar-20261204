"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from each
<input>/<id>.in file and writes {"ranked": [...]} to <output>/<id>.out.
At most 10 ids, each an eligible game (visits < 25000), likeliest first.
With no /input directory it reads a snapshot from stdin and prints the
answer to stdout (local testing only; the grader uses files).

How it works
-------------
A game breaks out when its visits reach 100,000 within 30 days of the
snapshot, so the daily-visits series has to keep growing, not just spike.
Two things are scored separately:

1. Week type, from the platform itself. The median daily-growth slope of
   the big established games (visits >= 25000) tells which kind of week
   the snapshot is: in a week where nothing breaks out that median is
   clearly negative (about -0.023 in the practice set), in a quiet week
   it sits near -0.01, in a normal week near 0, and in a viral week near
   +0.026. Below the gate the answer is an empty list, which is the only
   way to pass a no-breakout week. The week type also sets how many
   picks to make: 3 in a quiet week (only 2-4 breakouts exist, and every
   extra pick dilutes the DCG score), 5 in a normal week, 10 in a viral
   week (11-18 breakouts, so a full list is cheap).

2. Per-game score, a product of small factors so that every signal has
   to agree; one bad factor sinks the game. The signals, fitted on the
   12 public practice snapshots:
   - steady exponential growth: the least-squares slope of the 14 daily
     counts, normalised by their mean, peaks near 0.16/day. Below 0.05
     the game is flat; above ~0.25 it is usually a new launch or a
     spike that is about to fade.
   - no acceleration: second-half slope minus first-half slope near 0.
     Games whose growth is speeding up are mostly launches and spikes;
     the breakouts grow at a steady rate.
   - last-3-days mean 2-4x the previous 11 days, and the last day
     1.0-1.5x the last-3 mean: rising, but not a single-day spike that
     already faded (last day below 0.8x the last-3 mean scores zero).
   - no dominant day: the biggest single day under 25% of the 14-day
     total. Spike games concentrate their visits in one day.
   - quality: favorites/visits and session length, both rising with the
     breakout rate in the practice data.
   - age: games older than 60 days never broke out in the practice set
     (0 of 872 eligible), so they are rejected outright; under 10 days
     the history is thin, so they are discounted.
   - scale: the last-3-days mean has to be big enough, and a
     sustained-growth projection (daily visits compounding at the fitted
     slope for 30 days, capped) has to plausibly reach 100,000 total.
   - new launches (age <= 4 with at most 4 nonzero days) are scored on
     a separate branch: their slope is meaningless with so little
     history, so only favorites ratio, session length and last-3-days
     scale count. They are lottery tickets and only ever fill the
     bottom of a viral-week list.

Deterministic: no randomness, ties break by game id.
"""

import json
import math
import os
import statistics
import sys

# Week-type gate: median normalised slope of the big games. Below this,
# the snapshot is a no-breakout week and the answer is [].
GATE = -0.018
# Minimum per-game score to be picked at all.
FLOOR = 3.0
# Peak of the steady-growth slope curve, and its width.
SLOPE_PEAK = 0.16
SLOPE_WIDTH = 0.11
# Weight of the new-launch lottery branch.
NEW_WEIGHT = 25.0
# Discount for steady growers younger than 10 days.
YOUNG_DISCOUNT = 0.55


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def lin_slope(values):
    """Least-squares slope of values against 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    mid = (n - 1) / 2.0
    den = sum((i - mid) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mid) * (v - mean) for i, v in enumerate(values)) / den


def norm_slope(daily):
    mean = sum(daily) / len(daily) if daily else 0.0
    return lin_slope(daily) / max(1.0, mean)


def score_game(g):
    """Breakout score for one eligible game, 0 when it is not a candidate."""
    daily = g.get("daily_visits") or []
    if not daily:
        return 0.0
    n = len(daily)
    last3 = sum(daily[-3:]) / 3.0
    if last3 < 80:
        return 0.0
    visits = g.get("visits", 0)
    age = g.get("days_since_release", 0)
    if age > 60:
        return 0.0
    fav = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0) or 0
    nonzero = sum(1 for v in daily if v > 0)

    # Quality and scale terms, shared by both branches.
    fav_t = clamp(fav / 0.08, 0.35, 1.2)
    sess_t = clamp(sess / 16.0, 0.4, 1.1)
    scale_t = clamp(
        (math.log(max(1.0, last3)) - math.log(100.0))
        / (math.log(1000.0) - math.log(100.0)),
        0.0,
        1.0,
    )
    if last3 > 2000:
        scale_t *= 0.85

    # New launches: too little history for a slope, so judge them only
    # on quality and scale. A single nonzero day is worth more than a
    # few flat days, which usually means the launch already stalled.
    if age <= 4 and nonzero <= 4:
        launch_t = 1.0 if nonzero == 1 else 0.6
        return NEW_WEIGHT * fav_t * sess_t * (0.4 + 0.6 * scale_t) * launch_t

    mean = sum(daily) / n
    slope = lin_slope(daily) / max(1.0, mean)
    half = n // 2
    accel = norm_slope(daily[half:]) - norm_slope(daily[:half])
    prev = sum(daily[:-3]) / max(1, n - 3)
    ratio = last3 / max(1.0, prev)
    spike = daily[-1] / max(1.0, last3)
    biggest = max(daily) / max(1.0, sum(daily))

    # Steady growth, peaking near SLOPE_PEAK; flat games get a further cut.
    slope_t = math.exp(-((slope - SLOPE_PEAK) / SLOPE_WIDTH) ** 2)
    if slope < 0.05:
        slope_t *= 0.3
    # Steady, not accelerating. Short series (the 7-day example) make
    # the acceleration noisy, so it is only half trusted there.
    if abs(accel) <= 0.10:
        accel_t = 1.0
    else:
        accel_t = math.exp(-((abs(accel) - 0.10) / 0.10) ** 2)
    if n < 14:
        accel_t = 0.5 + 0.5 * accel_t
    # Recent lift: 2-4x is ideal, under 1.2x means no lift at all.
    if ratio < 1.2:
        ratio_t = 0.0
    elif ratio < 1.8:
        ratio_t = 0.5 + 0.5 * (ratio - 1.2) / 0.6
    elif ratio <= 5:
        ratio_t = 1.0
    elif ratio <= 10:
        ratio_t = 0.55
    else:
        ratio_t = 0.25
    # Last day still rising, not a faded spike.
    if spike < 0.8:
        spike_t = 0.0
    elif spike < 1.0:
        spike_t = 0.5 + 0.5 * (spike - 0.8) / 0.2
    elif spike <= 1.5:
        spike_t = 1.0
    elif spike <= 2.0:
        spike_t = 0.7
    else:
        spike_t = 0.4
    # No single dominant day.
    if biggest <= 0.25:
        biggest_t = 1.0
    elif biggest <= 0.4:
        biggest_t = 0.6
    else:
        biggest_t = 0.35
    # Age: thin history when young, proven staying power in the middle,
    # never a breakout past 60 days (already rejected above).
    if age < 10:
        age_t = YOUNG_DISCOUNT
    elif age <= 55:
        age_t = 1.0
    else:
        age_t = 0.5

    score = 100.0 * (
        slope_t * accel_t * ratio_t * spike_t * biggest_t
        * fav_t * sess_t * age_t * scale_t
    )
    # Sustained-growth projection: if daily visits kept compounding at
    # the fitted slope, would the game plausibly reach 100,000 visits?
    # The compounding multiplier is capped, so very steep slopes do not
    # inflate the projection without bound.
    if slope > 0:
        growth = ((1.0 + slope) ** 30 - 1.0) / (30.0 * max(0.01, slope))
    else:
        growth = 1.0
    growth = min(growth, 12.0)
    projected = visits + last3 * 30.0 * growth
    score *= 0.7 + 0.3 * min(projected / 100000.0, 1.0)
    return score


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    big = [g for g in games if g.get("visits", 0) >= 25000]
    if big:
        week_slope = statistics.median(
            norm_slope(g.get("daily_visits") or []) for g in big
        )
    else:
        week_slope = 0.0
    if week_slope < GATE:
        return []
    if week_slope < -0.005:
        limit = 3  # quiet week: 2-4 breakouts
    elif week_slope <= 0.012:
        limit = 5  # normal week: 4-8 breakouts
    else:
        limit = 10  # viral week: 11-18 breakouts

    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        score = score_game(g)
        if score >= FLOOR:
            scored.append((score, str(g["id"])))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:limit]]


def run_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    answer = {"ranked": rank_snapshot(snapshot)}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(answer, fh)
        fh.write("\n")


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    # Single-file mode, for local testing: main.py case.in case.out
    if in_dir.endswith(".in") and out_dir.endswith(".out"):
        try:
            run_file(in_dir, out_dir)
        except Exception:
            with open(out_dir, "w", encoding="utf-8") as fh:
                json.dump({"ranked": []}, fh)
        return 0
    if os.path.isdir(in_dir):
        names = sorted(
            name for name in os.listdir(in_dir) if name.endswith(".in")
        )
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            case = name[:-3]
            try:
                run_file(
                    os.path.join(in_dir, name),
                    os.path.join(out_dir, case + ".out"),
                )
            except Exception:
                # A bad case must not take the other cases down with it.
                continue
        return 0
    # Local-testing fallback: one snapshot on stdin, answer on stdout.
    try:
        snapshot = json.load(sys.stdin)
    except Exception:
        snapshot = {"games": []}
    json.dump({"ranked": rank_snapshot(snapshot)}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
