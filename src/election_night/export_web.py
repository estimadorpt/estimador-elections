"""The files the website's election night page reads.

    python -m src.election_night.export_web --web ../estimador-web
    python -m src.election_night.export_web --web ../estimador-web --record outputs/night_replay.parquet
    python -m src.election_night.export_web --draws outputs/night_2025.npz

`replay-<year>.json`: one past night as the projection would have told it, moment by moment: the count
so far, what was expected of the same parishes, the projection and its 90% margins, seats, each party's
chance of coming first, second or reaching a majority, and how far ahead of each other the three big
parties are (the page's needle). `replay-<year>-parishes.json`: every parish with its place in the order
of publication and its surprises, for the map. `record.json`: the errors of the projection and of simpler
methods on five past nights (replay.py's results, `--record`), and on the real clock of 2019.

The 2019 night comes in as it did, at the times rebuilt by scripts/rebuild_count_2019.py (clock.py).
Nobody kept the order of the others, so theirs is simulated (replay.order, `size`); it agrees with the
counts reported by the news in 2024 and 2025 to within half a point.

`--draws` writes the projected national votes themselves, for work that needs them draw by draw (who
moved where, src/vote_transfers): `votes` (moments, draws, 11), in the order of `lists`, abstention
last so that a row adds up to the roll, and `counted`, the share of the votes counted at each moment.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import numpy as np
import pandas as pd

from . import clock
from .cartogram import layout
from .parishes import CATEGORIES, DISTRICTS, ELECTIONS, PARTIES, largest_other, results
from .projection import Night, national_shares, seats, with_abstention
from .replay import (
    cds_part,
    counted_at,
    night,
    order,
    result,
    score,
    seats_by_district,
    simpler,
)

NIGHTS = (2025, 2024, 2022, 2019)
# The official count opens at 20:00 with the parishes finished by then: 6% of the votes in 2019, 9% in
# 2025. A replay starts there.
MOMENTS = (
    0, 0.08, 0.1, 0.12, 0.15, 0.18, 0.21, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
    0.8, 0.85, 0.9, 0.95, 1,
)  # fmt: skip
CLOCK_SHOWN = ("20:10", "20:50", "21:00", "21:30", "22:00", "23:00")
CLOCK_STEP = 0.008  # of the votes: the least that a moment of the 2019 night adds
# `--draws` keeps the start of the count too, before any official figure exists.
DRAWN_AT = (0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, *MOMENTS[2:])
ON_THE_MAP = 5  # the largest parties of the night
FOLDER = "public/data/elections/election-night"
LISTS = PARTIES + ["OTH"]
# The parties that can come first, as they sit from left to right: the needle leans to the one ahead.
AHEAD = (("PS", "AD"), ("PS", "CH"), ("AD", "CH"))
MAJORITY = 116
# What AD stood as: until 2022 PSD and CDS had lists of their own, added up here.
STOOD_AS = {2015: "PàF", 2019: "PSD+CDS", 2022: "PSD+CDS"}


def round_to(total: int, x: np.ndarray) -> np.ndarray:
    """Whole numbers that add up to `total`, by largest remainder."""
    x = np.asarray(x, float) * total / np.sum(x)
    low = np.floor(x).astype(int)
    low[np.argsort(low - x)[: total - low.sum()]] += 1
    return low


def leads(share: np.ndarray, z: np.ndarray) -> dict:
    """How far ahead the second party of each pair is, in points of the vote and in seats: the 90%
    range, the mean, and the chance that it is ahead at all (a tie counts half)."""
    out = {}
    for a, b in AHEAD:
        i, j = LISTS.index(a), LISTS.index(b)
        row = {}
        for name, x, digits in (("votes", 100 * share, 2), ("seats", z, 1)):
            d = x[:, j] - x[:, i]
            low, high = np.quantile(d, [0.05, 0.95])
            chance = (d > 0).mean() + (d == 0).mean() / 2
            # When nearly every draw agrees, the few that do not pull the mean out of the 90% range.
            mean = np.clip(d.mean(), low, high)
            row[name] = [round(float(q), digits) for q in (low, mean, high)]
            row[name].append(round(float(chance), 3))
        out[f"{a}-{b}"] = row
    return out


def moment(
    n: Night,
    counted: np.ndarray,
    seat_map: dict,
    other: dict,
    draws: int = 4000,
    exit_poll: Optional[tuple] = None,
    cds: Optional[np.ndarray] = None,
) -> dict:
    """What the page shows once these parishes are published. `cds`: see `cds_part`'s `stands`."""
    t, p = n.t, n.p
    state = n.update(counted)
    v = n.draws(state, n=draws, exit_poll=exit_poll)
    share = national_shares(v)
    z = seats(v, n.district_names, seat_map, other, cds_part(n, counted, cds)).sum(1)
    low, high = np.quantile(share, [0.05, 0.95], axis=0)
    zlow, zhigh = np.quantile(z, [0.05, 0.95], axis=0)
    tie = np.random.default_rng(0).random(z.shape) * 0.01
    place = np.argsort(-(z + tie), axis=1)
    first, second = (np.bincount(place[:, k], minlength=9) / len(z) for k in (0, 1))
    total = int(sum(seat_map[d] for d in n.district_names))
    out = {
        "counted": round(
            float(
                p.cast1[counted].sum()
                / (p.cast1[counted].sum() + state.voters_out.sum())
            ),
            4,
        ),
        "parishes": int(counted.sum()),
        "parties": {},
        "lead": leads(share, z),
    }
    votes = t.votes1[counted].sum(0)
    expected = (p.expected[counted] * p.cast1[counted, None]).sum(0)
    rounded, middle = round_to(total, z.mean(0)), share.mean(0)
    for k, name in enumerate(LISTS):
        # The seats add up to the house and the shares to one, so it is the margin that gives way: it always
        # holds the figure printed beside it.
        row = {
            "share": round(float(middle[k]), 4),
            "low": round(float(min(low[k], middle[k])), 4),
            "high": round(float(max(high[k], middle[k])), 4),
            "seats": int(rounded[k]),
            "seatsLow": int(min(zlow[k], rounded[k])),
            "seatsHigh": int(max(zhigh[k], rounded[k])),
            "first": round(float(first[k]), 3),
            "second": round(float(second[k]), 3),
            "majority": round(float((z[:, k] >= MAJORITY).mean()), 3),
        }
        if counted.any():
            row["count"] = round(float(votes[k] / votes.sum()), 4)
            row["expected"] = round(float(expected[k] / votes.sum()), 4)
        out["parties"][name] = row
    return out


def still_out(roll: np.ndarray, counted: np.ndarray) -> list:
    """Parishes counted by how many voters they have: why the first counts mislead."""
    out = []
    for low, high in ((0, 1000), (1000, 5000), (5000, 20000), (20000, np.inf)):
        here = (roll >= low) & (roll < high)
        out.append(
            {
                "from": int(low),
                "to": None if high == np.inf else int(high),
                "parishes": int(here.sum()),
                "counted": int((here & counted).sum()),
            }
        )
    return out


def clock_moments(n: Night) -> list:
    """The times of the 2019 night at which enough had changed: (time, mask of the parishes in)."""
    cast, out, last = n.p.cast1, [], -1.0
    for t in clock.times():
        counted = clock.counted_by(n.t.codes, t)
        share = cast[counted].sum() / cast.sum()
        if share - last >= CLOCK_STEP or counted.all():
            out.append((t, counted))
            last = share
        if counted.all():
            break
    return out


def the_map(n: Night, names: pd.Series, votes: np.ndarray) -> dict:
    """The parishes as the page draws them: squares by votes, in the shape of the country."""
    drawn = layout(n.t.place, votes, n.t.district)
    return {
        "about": "Shares in tenths of a point: what the parish gave, and that minus what was expected of it. "
        "A parish is drawn as a square of side unit x sqrt(votes), centred on x, y",
        "frame": [round(float(v), 1) for v in drawn["frame"]],
        "unit": round(float(drawn["unit"]), 5),
        "code": n.t.codes.tolist(),
        "name": names.tolist(),
        "district": [DISTRICTS[d] for d in n.district_names],
        "in": n.district_no.tolist(),
        "x": np.round(drawn["x"], 1).tolist(),
        "y": np.round(drawn["y"], 1).tolist(),
        "votes": votes.astype(int).tolist(),
    }


def surprises(n: Night, parties: np.ndarray, counted: np.ndarray) -> dict:
    """What each counted parish gave these parties, and how far from what was expected; 0 for the rest."""
    share = np.zeros((len(n.t), len(PARTIES)))
    share[counted] = (n.t.votes1[counted] / n.p.cast1[counted, None])[:, : len(PARTIES)]
    off = np.where(counted[:, None], share - n.p.expected[:, : len(PARTIES)], 0)
    tenths = lambda x: np.round(1000 * x).astype(int).tolist()
    return {
        "parties": [PARTIES[k] for k in parties],
        "share": {PARTIES[k]: tenths(share[:, k]) for k in parties},
        "surprise": {PARTIES[k]: tenths(off[:, k]) for k in parties},
    }


def outcome(year: int) -> dict:
    """What an election gave each list: its share of all votes cast, and its seats."""
    votes, won = result(year)
    return {
        k: {"share": round(float(votes[i] / votes.sum()), 4), "seats": int(won[i])}
        for i, k in enumerate(LISTS)
    }


def replay_files(year: int = 2025, seed: int = 0) -> tuple[dict, dict]:
    n = night(year)
    seat_map, other = seats_by_district(year), largest_other(n.t.first)
    by_clock = year == clock.NIGHT
    none = np.zeros(len(n.t), bool)
    if by_clock:
        sequence = clock.sequence(n.t.codes)
        steps = [(None, none)] + clock_moments(n)
    else:
        sequence = order(n, "size", seed)
        steps = [(f, counted_at(n, sequence, f) if f < 1 else ~none) for f in MOMENTS]
    moments = []
    for at, counted in steps:
        m = moment(n, counted, seat_map, other)
        share = float(n.p.cast1[counted].sum() / n.p.cast1.sum())
        m["at"] = round(share, 4) if by_clock else at
        if by_clock and at:
            m["time"] = at
        moments.append({**m, "sizes": still_out(n.t.registered1, counted)})
    first = n.t.votes0.sum(0) / n.t.votes0.sum()
    main = {
        "election": ELECTIONS[year],
        "previous": ELECTIONS[n.t.first],
        "parishes": len(n.t),
        "seats": int(sum(seat_map.values())),
        "order": "clock" if by_clock else "simulated",
        "names": {"AD": STOOD_AS[year]} if year in STOOD_AS else {},
        "polls": {k: round(float(n.national[i]), 4) for i, k in enumerate(PARTIES)},
        "before": {k: round(float(first[i]), 4) for i, k in enumerate(PARTIES)},
        "result": outcome(year),
        "moments": moments,
    }
    rank = np.empty(len(sequence), int)
    rank[sequence] = np.arange(len(sequence))
    k = np.sort(np.argsort(-n.t.votes1.sum(0)[: len(PARTIES)])[:ON_THE_MAP])
    parishes = {
        **the_map(n, results(year).name.reindex(n.t.codes), n.p.cast1),
        **surprises(n, k, ~none),
        "order": rank.tolist(),
    }
    return main, parishes


def national_draws(year: int = 2025, n: int = 4000, seed: int = 0) -> dict:
    """The projected votes of the country at every moment of the replay, draw by draw."""
    night_ = night(year)
    sequence, roll = order(night_, "size", seed), night_.t.registered1.sum()
    votes, counted = [], []
    for f in DRAWN_AT[:-1]:
        done = counted_at(night_, sequence, f)
        v = night_.draws(night_.update(done), n=n)
        votes.append(with_abstention(v, roll).astype("float32"))
        counted.append(night_.p.cast1[done].sum() / night_.p.cast1.sum())
    return {
        "votes": np.array(votes),
        "lists": np.array(CATEGORIES + ["ABS"], dtype="U5"),
        "counted": np.array(counted),
    }


def by_the_clock() -> dict:
    """The largest error on the two big parties at the times of the 2019 night, by method."""
    n = night(clock.NIGHT)
    truth = n.t.votes1.sum(0) / n.t.votes1.sum()
    out = {"time": [], "counted": [], "count": [], "regression": [], "projection": []}
    miss = lambda x: round(float(100 * np.abs(x[:2] - truth[:2]).max()), 2)
    for t in CLOCK_SHOWN:
        counted = clock.counted_by(n.t.codes, t)
        others = simpler(n, counted)
        projected = national_shares(n.draws(n.update(counted))).mean(0)
        out["time"].append(t)
        out["counted"].append(
            round(float(n.p.cast1[counted].sum() / n.p.cast1.sum()), 3)
        )
        out["count"].append(miss(others["raw"]))
        out["regression"].append(miss(others["regression"]))
        out["projection"].append(miss(projected))
    return out


def record(path: str) -> dict:
    """Mean error on the big parties, by method and share counted, from replay.py's results."""
    d = pd.read_parquet(path)
    s = score(d)
    out = {"nights": sorted(int(y) for y in d.year.unique()), "at": [], "methods": {}}
    out["at"] = sorted(float(f) for f in s.counted.unique() if f > 0)
    for m, name in {
        "raw": "count",
        "swing": "swing",
        "regression": "regression",
        "ours": "projection",
    }.items():
        g = s[s.method == m].set_index("counted")
        out["methods"][name] = [round(float(g.big[f]), 2) for f in out["at"]]
    g = s[s.method == "ours"].set_index("counted")
    out["hold"] = [round(float(g.in90[f]), 2) for f in out["at"]]
    out["seats"] = [round(float(g.seats[f]), 1) for f in out["at"]]
    # the most any replay gave a party that did not win, once votes were in
    ours = d[(d.method == "ours") & (d.counted > 0)]
    worst = ours.loc[ours.other_first.idxmax()]
    out["worstCall"] = {
        "night": int(worst.year),
        "counted": float(worst.counted),
        "chance": round(float(worst.other_first), 2),
    }
    out["clock"] = by_the_clock()
    return out


def write(folder: str, name: str, data: dict) -> None:
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def main(argv: Optional[list] = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--web", help="an estimador-web checkout")
    a.add_argument(
        "--record",
        default=None,
        help="replay.py's parquet (the size order, all nights)",
    )
    a.add_argument(
        "--nights", default=",".join(map(str, NIGHTS)), help='"" writes none'
    )
    a.add_argument("--jobs", type=int, default=2)
    a.add_argument("--draws", help="write the national votes, draw by draw (.npz)")
    a = a.parse_args(argv)
    if a.draws:
        np.savez_compressed(a.draws, **national_draws())
    if not a.web:
        return
    folder = os.path.join(a.web, FOLDER)
    if a.record:
        write(folder, "record.json", record(a.record))
    years = [int(y) for y in a.nights.split(",") if y]
    with ProcessPoolExecutor(a.jobs) as pool:
        for year, (main_file, parishes) in zip(years, pool.map(replay_files, years)):
            write(folder, f"replay-{year}.json", main_file)
            write(folder, f"replay-{year}-parishes.json", parishes)
            print(year)
            for m in main_file["moments"]:
                big = "  ".join(
                    f"{k} {100 * m['parties'][k]['share']:.1f}"
                    for k in ("AD", "PS", "CH")
                )
                lead = m["lead"]["PS-AD"]["votes"]
                print(
                    f"{m.get('time', ''):5s} {100 * m['at']:5.1f}%  {m['parishes']:5d} parishes  {big}"
                    f"   AD ahead of PS by {lead[1]:.1f} ({lead[0]:.1f} to {lead[2]:.1f})"
                )


if __name__ == "__main__":
    main()
