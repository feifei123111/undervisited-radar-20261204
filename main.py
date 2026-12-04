#!/usr/bin/env python3
"""Undervisited Radar - rank the Roblox games likeliest to break out.

Reads one snapshot (a JSON list of games) and writes {"ranked": [...]}
with the ids of the games expected to pass 100,000 visits within the
next 30 days, likeliest first.  Offline, standard library only,
deterministic: no randomness anywhere, ties break by game id.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_VISITS = 25_000     # candidates must sit below this many visits
BIG_VISITS = 25_000          # established games sit at or above this
TARGET_VISITS = 100_000      # the breakout bar, 30 days out
MAX_PICKS = 10               # the answer never holds more ids than this
GATE = -0.018                # median slope below this: a no-breakout week
LIST_LENGTHS = {"quiet": 3, "normal": 5, "viral": 10}
SCORE_FLOOR = 0.02           # picks weaker than this only dilute the score


# ---------------------------------------------------------------------------
# small numeric helpers

def num(game, key):
    """A game field as a float, 0.0 when missing or not numeric."""
    try:
        return float(game.get(key, 0))
    except (TypeError, ValueError):
        return 0.0


def series_of(game):
    """The daily_visits series as floats (any length, possibly empty)."""
    raw = game.get("daily_visits") or []
    out = []
    for value in raw:
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            out.append(0.0)
    return out


def lin_slope(values):
    """Least-squares slope of values regressed on 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    num_acc = 0.0
    den_acc = 0.0
    for i, value in enumerate(values):
        dx = i - mean_x
        num_acc += dx * (value - mean_y)
        den_acc += dx * dx
    if den_acc == 0:
        return 0.0
    return num_acc / den_acc


def norm_slope(series):
    """Daily-growth slope normalised by the series mean (per-day rate)."""
    if not series:
        return 0.0
    mean = sum(series) / len(series)
    if mean <= 0:
        return 0.0
    return lin_slope(series) / mean


def bump(x, peak, sigma):
    """Gaussian bump: 1.0 at the peak, fading with distance."""
    return math.exp(-0.5 * ((x - peak) / sigma) ** 2)


def ramp(x, knee, floor=0.3):
    """Saturating ramp in (floor, 1): a low value discounts, never vetoes."""
    if x <= 0:
        return floor
    return floor + (1.0 - floor) * (x / (x + knee))


# ---------------------------------------------------------------------------
# decision 1: what kind of week is it?

def week_type(games):
    """Classify the week from the big games' median normalised slope.

    Anchors seen in practice: about -0.023 when nothing breaks out,
    near -0.01 in a quiet week, near 0 in a normal week, near +0.026
    in a viral week.  Below the gate the only passing answer is empty.
    """
    slopes = [norm_slope(series_of(g)) for g in games
              if num(g, "visits") >= BIG_VISITS]
    if not slopes:
        return "normal"
    med = statistics.median(slopes)
    if med < GATE:
        return "none"
    if med < -0.005:
        return "quiet"
    if med < 0.013:
        return "normal"
    return "viral"


# ---------------------------------------------------------------------------
# decision 2: which games?  (one multiplicative score per game)

def regular_score(game):
    """Score a game with enough history for its slope to mean something.

    Every factor sits in (0, 1] and they multiply, so every signal has
    to agree before a game ranks well.
    """
    visits = num(game, "visits")
    age = num(game, "days_since_release")
    if age > 60:
        return 0.0            # older games never broke out in practice
    daily = series_of(game)
    if not daily or sum(daily) <= 0:
        return 0.0
    n = len(daily)
    mean = sum(daily) / n
    slope = lin_slope(daily) / mean

    # steady exponential growth, peaking near 0.17/day
    f_slope = bump(slope, 0.17, 0.13)

    # no acceleration: second-half slope minus first-half slope near 0;
    # the penalty is very wide, because genuine breakouts routinely
    # show large positive acceleration on this normalisation; it also
    # relaxes for short series (e.g. a 7-day example)
    half = n // 2
    if half >= 2 and n - half >= 2:
        accel = (lin_slope(daily[half:]) - lin_slope(daily[:half])) / mean
    else:
        accel = 0.0
    f_accel = bump(accel, 0.0, 0.55 * math.sqrt(14.0 / n))

    # recent momentum: last 3 days against the days before them
    last3 = daily[-3:]
    prev = daily[:-3]
    last_mean = sum(last3) / len(last3)
    if prev:
        prev_mean = sum(prev) / len(prev)
        if prev_mean > 0:
            ratio = last_mean / prev_mean
        else:
            ratio = 20.0 if last_mean > 0 else 0.0
        if ratio <= 0:
            f_ratio = 0.05
        elif ratio < 2.0:
            f_ratio = (ratio / 2.0) ** 1.2
        elif ratio <= 4.0:
            f_ratio = 1.0
        else:
            f_ratio = (4.0 / ratio) ** 0.4
        # the last day against the last-3 mean: 1.0-1.5x is healthy,
        # below 0.8x the spike already faded
        q = (daily[-1] / last_mean) if last_mean > 0 else 0.0
        if q < 0.8:
            f_last = 0.7 * (q / 0.8) ** 2
        elif q < 1.0:
            f_last = 0.7 + 0.3 * (q - 0.8) / 0.2
        elif q <= 1.5:
            f_last = 1.0
        else:
            f_last = 1.5 / q
    else:
        f_ratio = 0.5
        f_last = 0.5

    # no dominant day: the biggest day stays under 25% of the total
    dom = max(daily) / sum(daily)
    f_dom = 1.0 if dom <= 0.25 else (0.25 / dom) ** 2

    # quality: favorites ratio and session length (soft floors)
    f_fav = ramp(num(game, "favorites") / max(visits, 1.0), 0.04)
    f_sess = ramp(num(game, "avg_session_min"), 8.0)

    # thin history: under 10 days the score is discounted
    if age < 10:
        f_age = 0.45 + 0.55 * (age / 10.0)
    else:
        f_age = 1.0

    # sustained-growth projection: compound the last-3-days level at
    # the fitted slope (capped) for 30 days; the game must plausibly
    # reach the 100,000 bar together with the visits it already has
    growth = min(max(slope, 0.0), 0.25)
    projected = 0.0
    level = last_mean
    for _ in range(30):
        level *= 1.0 + growth
        projected += level
    reach = (visits + projected) / TARGET_VISITS
    # soft knee at the bar: falling short discounts gently, never vetoes
    f_proj = 1.0 if reach >= 1.0 else reach ** 0.75

    return (f_slope * f_accel * f_ratio * f_last * f_dom
            * f_fav * f_sess * f_age * f_proj)


def is_launch(game):
    """A brand-new game: released within 4 days, at most 4 nonzero days."""
    if num(game, "days_since_release") > 4:
        return False
    return sum(1 for v in series_of(game) if v > 0) <= 4


def launch_score(game):
    """Launches are scored on quality and scale only - no slope yet."""
    visits = num(game, "visits")
    f_fav = ramp(num(game, "favorites") / max(visits, 1.0), 0.04)
    f_sess = ramp(num(game, "avg_session_min"), 8.0)
    f_scale = 0.3 + 0.7 * min(1.0, visits / 20_000)
    return f_fav * f_sess * f_scale


def rank_games(games):
    """The ranked shortlist for one snapshot (possibly empty)."""
    kind = week_type(games)
    if kind == "none":
        return []
    limit = LIST_LENGTHS[kind]
    regular = []
    launches = []
    for game in games:
        if num(game, "visits") >= ELIGIBLE_VISITS:
            continue
        if is_launch(game):
            launches.append((launch_score(game), game.get("id")))
        else:
            score = regular_score(game)
            if score >= SCORE_FLOOR:
                regular.append((score, game.get("id")))
    regular.sort(key=lambda item: (-item[0], str(item[1])))
    picked = [gid for _score, gid in regular[:limit]]
    if kind == "viral" and launches:
        # in a viral week the newest launches are real candidates too:
        # cap the regular picks so the best launches fill the bottom
        picked = picked[:7]
        launches.sort(key=lambda item: (-item[0], str(item[1])))
        for _score, gid in launches:
            if len(picked) >= MAX_PICKS:
                break
            picked.append(gid)
    return picked


# ---------------------------------------------------------------------------
# input / output plumbing

def load_games(text):
    """Parse a snapshot: one JSON value holding the list of games."""
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("games", "data", "entries", "snapshot"):
            if isinstance(data.get(key), list):
                return data[key]
        return []
    # last resort: one game object per line
    games = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            games.append(item)
    return games


def answer(text):
    return {"ranked": rank_games(load_games(text))}


def process_file(src, dst):
    with open(src, "r", encoding="utf-8") as fh:
        result = answer(fh.read())
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(result, fh)
        fh.write("\n")


def process_dir(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for name in sorted(os.listdir(src_dir)):
        if name.endswith(".in"):
            process_file(os.path.join(src_dir, name),
                         os.path.join(dst_dir, name[:-3] + ".out"))


def stdin_answer():
    result = answer(sys.stdin.read())
    json.dump(result, sys.stdout)
    sys.stdout.write("\n")


def main(argv):
    args = argv[1:]
    if len(args) >= 2:
        src, dst = args[0], args[1]
        if os.path.isdir(src):
            process_dir(src, dst)
        elif os.path.isfile(src):
            process_file(src, dst)
        else:
            stdin_answer()      # documented fallback: snapshot on stdin
        return 0
    if len(args) == 1:
        src = args[0]
        if os.path.isdir(src):
            process_dir(src, src)
        elif os.path.isfile(src):
            with open(src, "r", encoding="utf-8") as fh:
                result = answer(fh.read())
            json.dump(result, sys.stdout)
            sys.stdout.write("\n")
        else:
            stdin_answer()
        return 0
    # grader mode: the snapshot is mounted under /input, answers go
    # to /output (the harness may point elsewhere via the environment)
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(in_dir):
        process_dir(in_dir, out_dir)
    else:
        stdin_answer()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
