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
2. Weigh staying power, and measure the gap. A logistic model scores
   each eligible game (visits < 25,000) on its cleaned level and trend,
   its last-five-days trend, its share of visits that became favorites,
   its session length, its age, its total visits, how big its spike was,
   whether a spike fell in the last five days, how fast it fell after
   its biggest day, and launch terms for games three days old or younger
   (no trend yet, so the level and the ramp between its first days carry
   the signal). Favorites share and session length are the staying-power
   signals: among steady growers, a low favorites share almost never
   breaks out while a mid-range one breaks out about half the time. Two
   features look straight at the finish line: the projection gap (the
   cleaned level grown at the cleaned trend for 30 days, plus visits so
   far, against the 100,000 target) and how recently the biggest day
   fell, since a breakout's peak is usually still warm.
3. Know when to say nothing, and when to fill the list. A week where
   nothing breaks out scores only the empty list, so platform drift and
   the typical eligible game's trend are combined into one discriminant:
   when both say the platform is cold, the answer is empty unless one
   game looks overwhelmingly strong. At the other end, a viral week
   holds more breakouts than the list can name, so when drift or the
   typical trend runs hot the list is filled to ten; in between, only
   games past a probability cutoff are named, because every wrong pick
   beyond the number of breakouts dilutes the score.

The weights below were fitted on the kit's 12 public practice snapshots
(logistic regression, L2 = 8.0, chosen by leave-one-snapshot-out
validation); see v1-dossier.md for the scores.
"""

import json
import math
import os

# Fitted logistic model. Each entry of MODEL lines up with one feature in
# the order returned by describe(): the intercept first, then one weight
# per feature; CENTER and SCALE are the training mean and standard
# deviation each feature is standardised with.
MODEL = {
    "intercept": -5.376359,
    "weights": [
        0.658223,  # log level (cleaned, last 3 days)
        0.685989,  # clean log-slope
        -0.477984,  # clean log-slope, last 5 days
        0.278914,  # favorites share
        0.460836,  # log session length
        -0.254628,  # log age
        0.21502,  # log total visits
        -0.154414,  # log spike size
        0.344728,  # spike in the last 5 days
        0.529355,  # slope after the biggest day
        -0.080509,  # is a launch (age <= 3 days)
        -0.046629,  # launch x log last-day visits
        0.06466,  # launch x favorites share x 10
        0.64811,  # log projection gap vs 100,000
        0.316828,  # peak recency, -log1p(days since biggest day)
        -0.035515,  # launch x log level
        0.203477,  # launch x log session length
        -0.036671,  # launch x ramp (first day to last day)
    ],
    "center": [
        4.536107, 0.002202, -0.007605, 0.052467, 2.454576, 3.572775,
        8.059432, 0.67794, 0.138065, -0.07781, 0.095484, 0.551015, 0.050801,
        -2.398404, -1.494044, 0.546451, 0.231564, 0.000945,
    ],
    "scale": [
        1.506718, 0.055242, 0.087577, 0.029847, 0.610916, 1.581743,
        1.316321, 0.802604, 0.344968, 0.144306, 0.293882, 1.726924, 0.186217,
        1.359594, 0.949361, 1.71371, 0.73945, 0.05814,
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
NONE_SCORE_BELOW = -0.35  # 2.2*log(drift) + 55*typical trend under this
# is a no-breakout week: the practice none weeks score -0.71 or lower,
# the coldest quiet week -0.10, so the line sits between with margin
STRONG_ENOUGH = 0.85  # ...unless one game is at least this strong
VIRAL_DRIFT = 1.60   # drift over this, or typical trend over VIRAL_TREND,
VIRAL_TREND = 0.012  # is a viral week (11+ breakouts): fill all ten slots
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
    """Turn one game's record into the eighteen model features, in order."""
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

    # Projection gap: grow the cleaned level at the cleaned trend
    # (capped, so one hot week cannot promise the moon) for 30 days and
    # set visits plus that projection against the 100,000 target.
    capped = max(-0.1, min(0.20, trend))
    if abs(capped) < 1e-9:
        projected = level * 30.0
    else:
        projected = (level * math.exp(capped)
                     * (math.exp(30.0 * capped) - 1.0)
                     / (math.exp(capped) - 1.0))
    gap = math.log((visits + projected) / 100000.0)

    # A launch has no trend to measure, but its ramp from first day to
    # last day still says whether it is catching on.
    if history >= 2:
        ramp = (math.log(max(1.0, nonzero[-1]) / max(1.0, nonzero[0]))
                / (history - 1))
        ramp = max(-0.5, min(1.0, ramp))
    else:
        ramp = 0.0

    log_level = math.log(max(1.0, level))
    log_session = math.log(max(1.0, min(session, 30.0)))
    return [
        log_level,
        trend,
        log_trend(cleaned[-5:]),
        favorites_share,
        log_session,
        math.log(max(1, age)),
        math.log(max(1, visits)),
        math.log(max(1.0, spike_size)),
        spiked_lately,
        after_peak,
        is_launch,
        is_launch * math.log(max(1.0, last_day)),
        is_launch * favorites_share * 10.0,
        gap,
        -math.log1p(len(days) - 1 - peak_at),
        is_launch * log_level,
        is_launch * log_session,
        is_launch * ramp,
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
    cold = 2.2 * math.log(max(drift, 0.2)) + 55.0 * typical_trend
    if cold < NONE_SCORE_BELOW and best_chance < STRONG_ENOUGH:
        return []  # a week where nothing breaks out: only [] passes

    if drift > VIRAL_DRIFT or typical_trend > VIRAL_TREND:
        # A viral week holds more breakouts than the list can name, so
        # every slot is worth filling with the likeliest games left.
        return [gid for chance, gid, level, trend in ranked
                if gid not in guarded][:KEEP_AT_MOST]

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
