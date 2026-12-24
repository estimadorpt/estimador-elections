"""The files the website's election night page reads.

    python -m src.election_night.export_web --web ../estimador-web
    python -m src.election_night.export_web --draws outputs/night_2025.npz

`replay-2025.json`: the night of 18 May 2025 as the projection would have told it, moment by moment:
the count so far, what was expected in the same parishes, the projection and its 90% margins, seats
and the chance of each party coming first. `replay-2025-parishes.json`: every parish with its place in
the order of publication and its surprises, for the map. `record.json`: the errors of the projection
and of simpler methods on five past nights (replay.py's results, `--record`).

The order in which parishes were published was not kept by anyone, so the replay uses a simulated one
(replay.order, `size`) that agrees with the counts reported at 20:14 and 21:00.

`--draws` writes the projected national votes themselves, for work that needs them draw by draw (who
moved where, src/vote_transfers): `votes` (moments, draws, 11), in the order of `lists`, abstention
last so that a row adds up to the roll, and `counted`, the share of the votes counted at each moment.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Optional

import numpy as np
import pandas as pd

from .cartogram import layout
from .parishes import CATEGORIES, DISTRICTS, ELECTIONS, PARTIES, largest_other, results
from .projection import Night, national_shares, seats, with_abstention
from .replay import counted_at, night, order, score, seats_by_district

MOMENTS = (
    0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1,
)  # fmt: skip
ON_THE_MAP = ["AD", "PS", "CH", "IL", "L"]
FOLDER = "public/data/elections/election-night"
LISTS = PARTIES + ["OTH"]


def round_to(total: int, x: np.ndarray) -> np.ndarray:
    """Whole numbers that add up to `total`, by largest remainder."""
    x = np.asarray(x, float) * total / np.sum(x)
    low = np.floor(x).astype(int)
    low[np.argsort(low - x)[: total - low.sum()]] += 1
    return low


def moment(
    n: Night, counted: np.ndarray, seat_map: dict, other: dict, draws: int = 4000
) -> dict:
    """What the page shows once these parishes are published."""
    t, p = n.t, n.p
    state = n.update(counted)
    v = n.draws(state, n=draws)
    share, z = national_shares(v), seats(v, n.district_names, seat_map, other).sum(1)
    low, high = np.quantile(share, [0.05, 0.95], axis=0)
    zlow, zhigh = np.quantile(z, [0.05, 0.95], axis=0)
    tie = np.random.default_rng(0).random(z.shape) * 0.01
    first = np.bincount(np.argmax(z + tie, 1), minlength=9) / len(z)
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
    }
    votes = t.votes1[counted].sum(0)
    expected = (p.expected[counted] * p.cast1[counted, None]).sum(0)
    rounded = round_to(total, z.mean(0))
    for k, name in enumerate(LISTS):
        row = {
            "share": round(float(share[:, k].mean()), 4),
            "low": round(float(low[k]), 4),
            "high": round(float(high[k]), 4),
            "seats": int(rounded[k]),
            "seatsLow": int(zlow[k]),
            "seatsHigh": int(zhigh[k]),
            "first": round(float(first[k]), 3),
        }
        if counted.any():
            row["count"] = round(float(votes[k] / votes.sum()), 4)
            row["expected"] = round(float(expected[k] / votes.sum()), 4)
        out["parties"][name] = row
    return out


def still_out(n: Night, counted: np.ndarray) -> list:
    """Votes counted by size of parish: why the first counts mislead."""
    roll = n.t.registered1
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


def replay_files(year: int = 2025, seed: int = 0) -> tuple[dict, dict]:
    n = night(year)
    seat_map, other = seats_by_district(year), largest_other(n.t.first)
    sequence = order(n, "size", seed)
    truth = n.t.votes1.sum(0)
    true_seats = seats(
        (n.in_district.T @ n.t.votes1)[None],
        n.district_names,
        seat_map,
        largest_other(year),
    )[0].sum(0)
    moments = []
    for f in MOMENTS:
        counted = counted_at(n, sequence, f) if f < 1 else np.ones(len(n.t), bool)
        moments.append(
            {
                **moment(n, counted, seat_map, other),
                "at": f,
                "sizes": still_out(n, counted),
            }
        )
    first = n.t.votes0.sum(0) / n.t.votes0.sum()
    main = {
        "election": ELECTIONS[year],
        "previous": ELECTIONS[n.t.first],
        "parishes": len(n.t),
        "seats": int(sum(seat_map.values())),
        "order": "simulated",
        "polls": {k: round(float(n.national[i]), 4) for i, k in enumerate(PARTIES)},
        "before": {k: round(float(first[i]), 4) for i, k in enumerate(PARTIES)},
        "result": {
            k: {
                "share": round(float(truth[i] / truth.sum()), 4),
                "seats": int(true_seats[i]),
            }
            for i, k in enumerate(LISTS)
        },
        "moments": moments,
    }
    rank = np.empty(len(sequence), int)
    rank[sequence] = np.arange(len(sequence))
    share = n.t.votes1 / n.p.cast1[:, None]
    names = results(year).name.reindex(n.t.codes)
    drawn = layout(n.t.place, n.p.cast1, n.t.district)
    k = [CATEGORIES.index(c) for c in ON_THE_MAP]
    parishes = {
        "about": "Shares in tenths of a point: what the parish gave, and that minus what was expected of it. "
        "A parish is drawn as a square of side unit x sqrt(votes), centred on x, y",
        "frame": [round(float(v), 1) for v in drawn["frame"]],
        "unit": round(float(drawn["unit"]), 5),
        "parties": ON_THE_MAP,
        "code": n.t.codes.tolist(),
        "name": names.tolist(),
        "district": [DISTRICTS[d] for d in n.district_names],
        "in": n.district_no.tolist(),
        "x": np.round(drawn["x"], 1).tolist(),
        "y": np.round(drawn["y"], 1).tolist(),
        "order": rank.tolist(),
        "votes": n.p.cast1.astype(int).tolist(),
        "share": {
            c: np.round(1000 * share[:, i]).astype(int).tolist()
            for c, i in zip(ON_THE_MAP, k)
        },
        "surprise": {
            c: np.round(1000 * (share[:, i] - n.p.expected[:, i])).astype(int).tolist()
            for c, i in zip(ON_THE_MAP, k)
        },
    }
    return main, parishes


def national_draws(year: int = 2025, n: int = 4000, seed: int = 0) -> dict:
    """The projected votes of the country at every moment of the replay, draw by draw."""
    night_ = night(year)
    sequence, roll = order(night_, "size", seed), night_.t.registered1.sum()
    votes, counted = [], []
    for f in MOMENTS[:-1]:
        done = counted_at(night_, sequence, f)
        v = night_.draws(night_.update(done), n=n)
        votes.append(with_abstention(v, roll).astype("float32"))
        counted.append(night_.p.cast1[done].sum() / night_.p.cast1.sum())
    return {
        "votes": np.array(votes),
        "lists": np.array(CATEGORIES + ["ABS"], dtype="U5"),
        "counted": np.array(counted),
    }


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
    a.add_argument("--draws", help="write the national votes, draw by draw (.npz)")
    a = a.parse_args(argv)
    if a.draws:
        np.savez_compressed(a.draws, **national_draws())
    if not a.web:
        return
    folder = os.path.join(a.web, FOLDER)
    main_file, parishes = replay_files()
    write(folder, "replay-2025.json", main_file)
    write(folder, "replay-2025-parishes.json", parishes)
    if a.record:
        write(folder, "record.json", record(a.record))
    for m in main_file["moments"]:
        big = "  ".join(
            f"{k} {100 * m['parties'][k]['share']:.1f}" for k in ("AD", "PS", "CH")
        )
        print(f"{100 * m['at']:5.1f}%  {m['parishes']:5d} parishes  {big}")


if __name__ == "__main__":
    main()
