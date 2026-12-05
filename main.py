#!/usr/bin/env python3
"""Undervisited Radar - rank the Roblox games likeliest to break out.

Reads one snapshot (a JSON list of games) and writes {"ranked": [...]}
with the ids of the games expected to pass 100,000 visits within the
next 30 days, likeliest first.  Offline, standard library only,
deterministic: no randomness anywhere, ties break by game id.

Method, in one paragraph: growth is judged in log space.  A game whose
daily visits compound steadily has a straight line when the counts are
logged, so the least-squares slope of log(daily + 1) is its daily
growth rate and the fit's R^2 says how steady that growth is.  The
score adds saturating ramps over the growth rate, the steadiness, the
recent-versus-earlier momentum, the favourites ratio, the session
length and the current scale, then subtracts penalties for a single
dominant day, for a growth spike in the fade-prone age band, for old
age, and for a 30-day projection that cannot reach the breakout bar.
Brand-new games are scored on a separate branch (scale and quality
only).  A week-level gate reads the median log-slope of the big
established games: when the whole platform is sliding, the honest
answer is an empty list.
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

WEEK_GATE = -0.016           # median big-game log-slope below this: empty list
QUIET_BELOW = -0.004         # week signal bands set the list-length cap
NORMAL_BELOW = 0.010
CAP_QUIET = 3
CAP_NORMAL = 5
SCORE_FLOOR = 0.55           # picks weaker than this only dilute the score
DECAY_RATIO = 0.35           # stop once scores fall under this share of the top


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


def sat(x, k):
    """Saturating ramp: x / (x + k) for positive x, else 0."""
    if x <= 0:
        return 0.0
    return x / (x + k)


def log_fit(values):
    """Least squares on log(values + 1) against 0..n-1.

    Returns (slope, r_squared): the daily growth rate of a steady
    compounder and how straight the logged line is.  R^2 is floored
    at 0; a constant series has slope 0 and R^2 0.
    """
    n = len(values)
    if n < 2:
        return 0.0, 0.0
    logs = [math.log(v + 1.0) for v in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(logs) / n
    num_acc = 0.0
    den_acc = 0.0
    for i, y in enumerate(logs):
        dx = i - mean_x
        num_acc += dx * (y - mean_y)
        den_acc += dx * dx
    if den_acc == 0:
        return 0.0, 0.0
    slope = num_acc / den_acc
    intercept = mean_y - slope * mean_x
    ss_res = 0.0
    ss_tot = 0.0
    for i, y in enumerate(logs):
        fit = intercept + slope * i
        ss_res += (y - fit) ** 2
        ss_tot += (y - mean_y) ** 2
    if ss_tot <= 0:
        return slope, 0.0
    r2 = 1.0 - ss_res / ss_tot
    return slope, max(0.0, min(1.0, r2))


# ---------------------------------------------------------------------------
# per-game features

def game_features(game):
    """Every number the score reads, or None when there is no series.

    A game with no daily counts, or counts that sum to zero, carries
    no signal at all and is never scored.
    """
    daily = series_of(game)
    if not daily or sum(daily) <= 0:
        return None
    n = len(daily)
    lslope, r2 = log_fit(daily)
    last3 = sum(daily[-3:]) / len(daily[-3:])
    if n > 3:
        earlier = daily[:-3]
        prev = sum(earlier) / len(earlier)
        lratio = math.log((last3 + 1.0) / (prev + 1.0))
    else:
        lratio = 0.0
    q = (daily[-1] / last3) if last3 > 0 else 0.0
    dom = max(daily) / sum(daily)
    visits = num(game, "visits")
    fav = num(game, "favorites") / max(visits, 1.0)
    sess = num(game, "avg_session_min")
    age = num(game, "days_since_release")
    nz = sum(1 for v in daily if v > 0)

    # 30-day projection: compound the last-3-days level at the fitted
    # log growth rate (capped) and add the visits already banked
    growth = math.exp(lslope) - 1.0
    growth = max(0.0, min(0.35, growth))
    projected = visits
    level = last3
    for _ in range(30):
        level *= 1.0 + growth
        projected += level

    return {
        "lslope": lslope,
        "r2": r2,
        "last3": last3,
        "lratio": lratio,
        "q": q,
        "dom": dom,
        "fav": fav,
        "sess": sess,
        "age": age,
        "nz": nz,
        "proj": projected,
    }


def week_signal(games):
    """Median log-slope of the big established games.

    The platform's own drift is the week's fingerprint: strongly
    negative in a week where nothing breaks out, near zero in a
    normal week, positive in a viral one.
    """
    slopes = []
    for game in games:
        if num(game, "visits") < BIG_VISITS:
            continue
        daily = series_of(game)
        if len(daily) < 2:
            continue
        slope, _r2 = log_fit(daily)
        slopes.append(slope)
    if not slopes:
        return 0.0
    return statistics.median(slopes)


# ---------------------------------------------------------------------------
# scoring

def q_band(q):
    """The last day against the last-3 mean: 0.8..1.6 is a healthy top,
    a collapse under 0.5 means the spike has already faded."""
    if 0.8 <= q <= 1.6:
        return 1.0
    if q > 0.5:
        return 0.5
    return 0.0


def regular_score(f):
    """Additive score for a game with enough history to fit a line."""
    s = 1.0 * sat(f["lslope"], 0.06)
    s += 2.0 * f["r2"] * sat(min(f["lslope"], 0.28), 0.07)
    s += 0.7 * sat(f["lratio"], 0.7)
    s += 0.9 * sat(f["fav"], 0.03)
    s += 0.65 * sat(f["sess"], 7.0)
    s += 1.22 * sat(f["last3"], 300.0)
    s += 0.5 * q_band(f["q"])
    # one dominant day: the visit total is a spike, not a trend
    s -= 1.0 * 3.0 * max(0.0, f["dom"] - 0.30)
    # extreme slope in the 5..14 day band is the classic launch fade;
    # the same slope at other ages is discounted far less
    fade = max(0.0, f["lslope"] - 0.32)
    fade *= 1.0 if 5 <= f["age"] <= 14 else 0.35
    s -= 0.7 * 3.0 * fade
    if f["age"] > 90:
        s -= 1.0
    if f["proj"] < TARGET_VISITS:
        s -= 0.8
    return s


def launch_score(f):
    """Brand-new games: no line to fit yet, so scale and quality only."""
    inner = (0.45 * sat(f["last3"], 200.0)
             + 0.25 * sat(f["fav"], 0.03)
             + 0.15 * sat(f["sess"], 7.0)
             + 0.15 * sat(f["lratio"], 2.0))
    return 2.2 * inner


def score_game(game):
    """A game's score, or None when it carries no usable signal."""
    f = game_features(game)
    if f is None:
        return None
    if f["age"] <= 5 and f["nz"] <= 6:
        return launch_score(f)
    return regular_score(f)


# ---------------------------------------------------------------------------
# the shortlist

def rank_games(games):
    """The ranked shortlist for one snapshot (possibly empty)."""
    ws = week_signal(games)
    if ws < WEEK_GATE:
        return []
    scored = []
    for game in games:
        if num(game, "visits") >= ELIGIBLE_VISITS:
            continue
        score = score_game(game)
        if score is None:
            continue
        scored.append((score, str(game.get("id"))))
    scored.sort(key=lambda item: (-item[0], item[1]))

    picked = []
    top = None
    for score, gid in scored:
        if score < SCORE_FLOOR:
            break
        if top is None:
            top = score
        elif score < top * DECAY_RATIO:
            break
        picked.append(gid)
        if len(picked) >= MAX_PICKS:
            break

    if ws < QUIET_BELOW:
        cap = CAP_QUIET
    elif ws < NORMAL_BELOW:
        cap = CAP_NORMAL
    else:
        cap = MAX_PICKS
    return picked[:cap]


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
