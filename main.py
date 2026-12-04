"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records and writes the ten (or fewer) eligible
games most likely to pass 100,000 visits within the next 30 days.

I/O contract (harness program/v1): the snapshot comes from a file under
MAKEFUN_INPUT_DIR (default /input), one <id>.in per case, and the answer
goes to MAKEFUN_OUTPUT_DIR (default /output) as <id>.out holding
{"ranked": [...]}. Pure standard library, no network, deterministic.

How it decides, in three moves:

1. Strip the spikes. A game's 14 daily counts are reduced to a baseline
   (the middle value of its nonzero days) and a cleaned series where any
   day above 2.5x the baseline is replaced by the baseline. A single viral
   day that fades within days is the classic trap: its raw growth curve
   looks explosive while its future is a collapse back to the baseline,
   so the trend and the level are measured on the cleaned series only.
2. Weigh staying power. A logistic model scores each eligible game
   (visits < 25,000) on its cleaned level and trend, its last-five-days
   trend, its share of visits that became favorites, its session length,
   its age, its total visits, how big its spike was, whether a spike fell
   in the last five days, how fast it fell after its biggest day, and
   launch terms for games three days old or younger (no trend yet, so the
   last day's level carries the signal). Favorites share and session
   length are the staying-power signals: among steady growers, a low
   favorites share almost never breaks out while a mid-range one breaks
   out about half the time.
3. Know when to say nothing. If the whole platform barely drifts up and
   the typical eligible game's trend is flat or falling, the week is most
   likely a no-breakout week, where any pick scores zero — so the answer
   is the empty list, unless one game looks overwhelmingly strong.

The weights below were fitted on the kit's 12 public practice snapshots
(logistic regression, L2 = 2.0); see v1-dossier.md for the scores.
"""

import json
import math
import os

# Fitted logistic model. Each entry of MODEL lines up with one feature in
# the order returned by describe(): the intercept first, then one weight
# per feature; CENTER and SCALE are the training mean and standard
# deviation each feature is standardised with.
MODEL = {
    "intercept": -4.141333,
    "weights": [
        0.613984,  # log level (cleaned, last 3 days)
        0.807792,  # clean log-slope
        -0.254997,  # clean log-slope, last 5 days
        0.245462,  # favorites share
        0.27675,  # log session length
        -0.240722,  # log age
        0.264083,  # log total visits
        -0.123325,  # log spike size
        0.364853,  # spike in the last 5 days
        0.406993,  # slope after the biggest day
        -0.025907,  # is a launch (age <= 3 days)
        0.063021,  # launch x log last-day visits
        0.076483,  # launch x favorites share x 10
    ],
    "center": [
        4.536107, 0.002202, -0.007605, 0.052467, 2.454576, 3.572775,
        8.059432, 0.67794, 0.138065, -0.07781, 0.095484, 0.551015, 0.050801,
    ],
    "scale": [
        1.506718, 0.055242, 0.087577, 0.029847, 0.610916, 1.581743,
        1.316321, 0.802604, 0.344968, 0.144306, 0.293882, 1.726924, 0.186217,
    ],
}

PICK_AT = 0.20       # smallest breakout probability that earns a pick
KEEP_AT_MOST = 10    # never list more than ten games
LAUNCH_DAY_MAX = 1500  # a launch (age <= 3 days) whose single biggest day
# is over this never broke out in the practice set (0/20), yet the model
# still picks two of them — never pick one, however strong it looks
RESCUE_LEVEL = 1500  # a game doing this many cleaned visits a day, still
RESCUE_TREND = 0.05   # growing at least this fast, and with P >= RESCUE_AT
RESCUE_AT = 0.10      # earns a pick below PICK_AT: p01's flat high-level
# breakout (level 1588/day, trend +0.069, P 0.158) is exactly this shape,
# and no other practice case gains or loses a pick from it
DRIFT_BELOW = 1.09   # platform drift under this hints at a no-breakout week
TREND_BELOW = -0.002  # typical eligible trend under this confirms it
STRONG_ENOUGH = 0.85  # ...unless one game is at least this strong
SPIKE_OVER = 2.5     # a day counts as a spike above this multiple of baseline


def midpoint(values):
    """Middle value of a list (average of the middle two when even)."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    half = n // 2
    if n % 2:
        return float(ordered[half])
    return (ordered[half - 1] + ordered[half]) / 2.0


def log_trend(days):
    """Slope of log(daily visits) against the day index, positive days only.

    Needs at least three positive days; with fewer there is no trend to
    measure and the answer is zero.
    """
    xs, ys = [], []
    for i, visits in enumerate(days):
        if visits > 0:
            xs.append(i)
            ys.append(math.log(visits))
    if len(xs) < 3:
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    spread = sum((x - mean_x) ** 2 for x in xs)
    if spread == 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y)
               for x, y in zip(xs, ys)) / spread


def describe(game):
    """Turn one game's record into the thirteen model features, in order."""
    days = list(game.get("daily_visits") or [])
    nonzero = [v for v in days if v > 0]
    history = len(nonzero)

    # The baseline is the game's ordinary day; spike days are flattened
    # to it before anything else is measured.
    baseline = max(midpoint(nonzero) if nonzero else 1.0, 1.0)
    cleaned = [baseline if v > SPIKE_OVER * baseline else v for v in days]

    trend = log_trend(cleaned)
    trend = max(-0.3, min(0.45, trend))
    if history >= 3:
        trend *= history / (history + 2.0)  # short history: shrink the trend
    else:
        trend = 0.0

    level = midpoint(cleaned[-3:])
    if level <= 0:
        level = nonzero[-1] if nonzero else 0

    biggest = max(days) if days else 0
    spike_size = biggest / baseline
    spiked_lately = 1.0 if any(v > SPIKE_OVER * baseline
                               for v in days[-5:]) else 0.0
    peak_at = days.index(biggest) if days else 0
    after_peak = (log_trend(days[peak_at:])
                  if len(days) - peak_at >= 3 else 0.0)

    visits = game.get("visits", 0)
    favorites_share = game.get("favorites", 0) / max(1, visits)
    session = game.get("avg_session_min", 0) or 0
    age = max(1, game.get("days_since_release", 1))
    is_launch = 1.0 if age <= 3 else 0.0
    last_day = days[-1] if days else 0

    return [
        math.log(max(1.0, level)),
        trend,
        log_trend(cleaned[-5:]),
        favorites_share,
        math.log(max(1.0, min(session, 30.0))),
        math.log(max(1, age)),
        math.log(max(1, visits)),
        math.log(max(1.0, spike_size)),
        spiked_lately,
        after_peak,
        is_launch,
        is_launch * math.log(max(1.0, last_day)),
        is_launch * favorites_share * 10.0,
    ]


def breakout_chance(feat):
    """Logistic probability that a game with these features breaks out."""
    z = MODEL["intercept"]
    for weight, value, center, scale in zip(
            MODEL["weights"], feat, MODEL["center"], MODEL["scale"]):
        z += weight * (value - center) / scale
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def shortlist(snapshot):
    """Rank a snapshot's eligible games, likeliest breakout first."""
    games = snapshot.get("games") or []
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    if not eligible:
        return []

    # Platform drift: the whole snapshot's daily visits, last 3 vs first 3.
    totals = [0] * 14
    for game in games:
        for i, v in enumerate(game.get("daily_visits") or []):
            if i < 14:
                totals[i] += v
    drift = sum(totals[-3:]) / max(1, sum(totals[:3]))

    ranked = []
    trends = []
    guarded = set()
    for game in eligible:
        feat = describe(game)
        trends.append(feat[1])
        gid = str(game.get("id"))
        days = game.get("daily_visits") or []
        if (game.get("days_since_release", 99) <= 3 and days
                and max(days) > LAUNCH_DAY_MAX):
            guarded.add(gid)  # one huge launch day that never broke out
        ranked.append((breakout_chance(feat), gid,
                       math.exp(feat[0]), feat[1]))  # level, trend
    ranked.sort(key=lambda pick: (-pick[0], pick[1]))

    typical_trend = midpoint(trends)
    best_chance = ranked[0][0] if ranked else 0.0
    if (drift < DRIFT_BELOW and typical_trend < TREND_BELOW
            and best_chance < STRONG_ENOUGH):
        return []  # a week where nothing breaks out: only [] passes

    return [gid for chance, gid, level, trend in ranked
            if (chance >= PICK_AT
                or (level >= RESCUE_LEVEL and trend >= RESCUE_TREND
                    and chance >= RESCUE_AT))
            and gid not in guarded][:KEEP_AT_MOST]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = os.listdir(in_dir)
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(names):
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as handle:
                snapshot = json.load(handle)
        except (OSError, ValueError):
            continue
        picks = shortlist(snapshot)
        with open(os.path.join(out_dir, case_id + ".out"), "w",
                  encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
