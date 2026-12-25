"""Past nights replayed: this projection against simpler methods, for several orders of publication.

    python -m src.election_night.replay --orders size --seeds 2 --out outputs/night_replay.parquet
    python -m src.election_night.replay --show outputs/night_replay.parquet

Each night (2015, 2019, 2022, 2024, 2025) is projected with links learned only from the elections
before it, the polls as they stood two days before, and the parishes counted so far. The true order
of publication was not kept by anyone; `size` (small parishes first, with luck, the Azores later)
reproduces the counts reported at 20:14 and 21:00 on the night of 2025 within half a point.

The simpler methods: `raw`, the count itself; `swing`, the average change so far applied everywhere;
`district`, the same by constituency; `regression`, a ridge regression of the change on past vote,
size, turnout, census traits and constituency, as many newsrooms run.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.seat_maps import seat_map

from .covariance import logit
from .parishes import (
    CATEGORIES,
    DISTRICTS,
    ELECTIONS,
    INPUTS,
    PAIRS,
    PARTIES,
    K,
    Transition,
    cds_apart,
    cds_before,
    district_of,
    largest_other,
    results,
    transition,
)
from .projection import SPREAD, Night, national_shares, seats

FRACTIONS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9)
ORDERS = ("size", "sizetight", "district", "municipality", "random", "north", "south")
NIGHTS = (2025, 2024, 2022, 2019, 2015)
BIG = {
    2015: ["AD", "PS"],
    2019: ["AD", "PS"],
    2022: ["AD", "PS", "CH"],
    2024: ["AD", "PS", "CH"],
    2025: ["AD", "PS", "CH"],
}


# In votes. With 100 the division itself comes out closer, but the seats of 2015, 2019 and 2022 no better.
CDS_WEIGHT = 5000


@lru_cache(maxsize=None)
def polls_before(year: int) -> Dict[str, float]:
    with open(os.path.join(INPUTS, "polls_before.json"), encoding="utf-8") as f:
        return json.load(f)["shares"][str(year)]


@lru_cache(maxsize=None)
def seats_by_district(year: int) -> Dict[str, int]:
    name = {v: k for k, v in DISTRICTS.items()}
    return {name[d]: int(n) for d, n in seat_map(ELECTIONS[year]).items()}


def not_standing(t: Transition) -> List[str]:
    """The parties without a list of their own that year (Chega and Iniciativa Liberal in 2015): the
    ballot is known before the vote."""
    return [p for k, p in enumerate(PARTIES) if t.votes1[:, k].sum() == 0]


def night(year: int, **options) -> Night:
    first = next(a for a, b in PAIRS if b == year)
    t = transition(first, year)
    return Night(t, polls_before(year), absent=not_standing(t), **options)


def still_to_come(n: Night, counted: np.ndarray) -> np.ndarray:
    """The part of each constituency's expected voters whose parishes are not counted yet; exactly 0 for
    one that is all in."""
    of = lambda v: np.bincount(n.district_no, v, len(n.district_names))
    return of(n.p.voters * ~counted) / of(n.p.voters)


def cds_part(
    n: Night, counted: np.ndarray, stands: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """The part of AD's votes that a CDS list of its own holds, in the constituencies where one stands:
    the parishes counted so far, leaning on the last time it stood there (`CDS_WEIGHT` votes, fewer as
    the constituency fills up and none once it is all in).
    `stands` says where that is, a mask over the constituencies: the ballot is known before the vote.
    """
    here = lambda v, which: np.bincount(
        n.district_no[which], v[which], len(n.district_names)
    )
    if stands is None:
        stands = here(n.t.cds1, slice(None)) > 0
    own, both = here(n.t.cds1, counted), here(n.t.votes1[:, 0], counted)
    before = cds_before(n.t.second) if stands.any() else {}
    lean = CDS_WEIGHT * still_to_come(n, counted)
    return {
        d: (own[j] + lean[j] * before.get(d, 0.15)) / max(both[j] + lean[j], 1.0)
        for j, d in enumerate(n.district_names)
        if stands[j]
    }


def order(n: Night, kind: str = "size", seed: int = 0) -> np.ndarray:
    """Parish numbers in the order they are published."""
    r = np.random.default_rng(1000 + seed)
    t, luck = n.t, lambda sd: sd * r.normal(size=len(n.t))
    size = np.log(np.clip(t.registered1, 20, None))
    azores = 3.0 * (t.district == "40")  # their polls close an hour later

    def together(label: np.ndarray, sd: float) -> np.ndarray:
        u, i = np.unique(label, return_inverse=True)
        return sd * r.normal(size=len(u))[i]

    if kind == "size":
        x = size + luck(0.9) + azores
    elif kind == "sizetight":
        x = size + luck(0.4) + azores
    elif kind == "district":
        x = size + luck(0.7) + together(t.district, 0.8) + azores
    elif kind == "municipality":
        x = size + luck(0.6) + together(t.municipality, 0.8) + azores
    elif kind == "random":
        x = luck(1.0)
    elif kind in ("north", "south"):
        x = (
            size
            + luck(0.7)
            + (-1 if kind == "north" else 1) * t.place[:, 0] / 150
            + azores
        )
    else:
        raise ValueError(kind)
    return np.argsort(x)


def counted_at(n: Night, sequence: np.ndarray, share_of_votes: float) -> np.ndarray:
    """Mask of the parishes published when that share of the votes has been counted."""
    cast = n.p.cast1
    m = (
        np.searchsorted(np.cumsum(cast[sequence]) / cast.sum(), share_of_votes) + 1
        if share_of_votes > 0
        else 0
    )
    out = np.zeros(len(sequence), bool)
    out[sequence[:m]] = True
    return out


def simpler(n: Night, counted: np.ndarray) -> Dict[str, np.ndarray]:
    """National shares the simpler methods would give at the same moment."""
    from sklearn.linear_model import RidgeCV

    p, t, o, u = n.p, n.t, counted, ~counted
    share = t.votes1[o] / p.cast1[o, None]
    change, w = share - p.share0[o], p.cast1[o]
    count = t.votes1[o].sum(0)
    out = {"raw": count / count.sum()}
    more = (
        w.sum() / (t.registered1[o] * p.turnout0[o]).sum()
    )  # turnout against last time, so far
    voters = np.clip(t.registered1[u] * p.turnout0[u] * more, 0, t.registered1[u])

    def total(expected: np.ndarray, voters: np.ndarray) -> np.ndarray:
        e = np.clip(expected, 0, None)
        v = count + (voters[:, None] * e / e.sum(1, keepdims=True)).sum(0)
        return v / v.sum()

    swing = (w[:, None] * change).sum(0) / w.sum()
    out["swing"] = total(p.share0[u] + swing, voters)
    d, nd = n.district_no, len(n.district_names)
    each = np.array([np.bincount(d[o], w * change[:, k], nd) for k in range(K)]).T
    each = (each + 20000 * swing) / (np.bincount(d[o], w, nd)[:, None] + 20000)
    out["district"] = total(p.share0[u] + each[d[u]], voters)
    x = np.column_stack([p.past, p.size, p.turn, p.census, n.in_district])
    ridge = (
        lambda y: RidgeCV(alphas=np.logspace(-1, 3, 9))
        .fit(x[o], y, sample_weight=w / w.mean())
        .predict(x[u])
    )
    turnout = logit(p.turnout0[u]) + ridge(
        logit(p.cast1[o] / t.registered1[o]) - logit(p.turnout0[o])
    )
    out["regression"] = total(
        p.share0[u] + ridge(change), t.registered1[u] / (1 + np.exp(-turnout))
    )
    return out


def result(year: int) -> Tuple[np.ndarray, np.ndarray]:
    """The final votes of the country by category, and the seats of the nine lists."""
    by_district = lambda v: v.groupby(v.index.map(district_of)).sum()
    votes = by_district(results(year)[CATEGORIES])
    own = by_district(cds_apart(year)) / votes.AD
    z = seats(
        votes.values[None],
        list(votes.index),
        seats_by_district(year),
        largest_other(year),
        own.to_dict(),
    )
    return votes.values.sum(0), z[0].sum(0)


# --- exit polls --------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def exit_polls(path: str) -> pd.DataFrame:
    """Average of the exit polls published at 20:00 for each legislative election, in per cent."""
    party = {"PSD": "AD", "CDS": "AD", "PAF": "AD", "AD": "AD"}
    d = pd.read_csv(path, low_memory=False)
    d = d[
        (d.election == "legislative")
        & (d.kind == "estimate")
        & (d.area == "national")
        & d.entity.notna()
    ].copy()
    d["party"] = (
        d.entity.str.split(":")
        .str[-1]
        .map(lambda e: party.get(e, e if e in CATEGORIES else None))
    )
    d["value"] = d[["low", "high"]].mean(axis=1).fillna(d.point)
    d["year"] = d.election_date.str[:4].astype(int)
    d = d.dropna(subset=["party", "value"]).drop_duplicates(
        ["year", "pollster", "entity"]
    )
    return (
        d.groupby(["year", "pollster", "party"])
        .value.sum()
        .unstack("party")
        .groupby(level=0)
        .mean()
    )


def exit_poll(path: str, year: int) -> Tuple[np.ndarray, np.ndarray]:
    """(shares, sds) for `draws`: the errors are those of the exit polls of earlier elections."""
    d = exit_polls(path)
    share, sd = np.full(K, np.nan), np.full(K, np.nan)
    misses = {}
    for y in [y for y in d.index if y < year]:
        v = results(y)[CATEGORIES].sum()
        misses[y] = d.loc[y] - 100 * v.reindex(d.columns) / v.sum()
    past = pd.DataFrame(misses).T
    for k, c in enumerate(CATEGORIES[:8]):
        if c in d.columns and np.isfinite(d.loc[year, c]):
            big = c in ("AD", "PS") or d.loc[year, c] > 12
            pool = (
                past[["AD", "PS"]]
                if big
                else past[[x for x in ("IL", "L", "CDU", "BE", "PAN") if x in past]]
            )
            error = (
                np.sqrt(np.nanmean(pool.values.astype(float) ** 2))
                if len(pool)
                else np.nan
            )
            share[k], sd[k] = (
                d.loc[year, c] / 100,
                np.nanmax([error, 1.2 if big else 0.4]) / 100,
            )
    return share, sd


# --- replays -----------------------------------------------------------------------------------


def _job(a) -> list:
    year, kind, seed_list, fractions, exits, options = a
    n = night(year, **options)
    cats, truth = CATEGORIES, n.p.t.votes1.sum(0) / n.p.cast1.sum()
    other = largest_other(n.t.first)
    seat = seats_by_district(year)
    true_seats = result(year)[1]
    first = int(np.argmax(true_seats))
    versions = {"ours": {}, "no polls": {"polls": False}}
    if exits:
        versions["exit polls"] = {"exit_poll": exit_poll(exits, year)}
    rows = []
    for seed in seed_list:
        sequence = order(n, kind, seed)
        for f in fractions:
            if f == 0 and (seed or kind != "size"):
                continue
            counted = counted_at(n, sequence, f)
            at = dict(
                year=year, order=kind, seed=seed, counted=f, parishes=int(counted.sum())
            )
            if f > 0:
                for name, x in simpler(n, counted).items():
                    rows.append(
                        {
                            **at,
                            "method": name,
                            **{
                                f"e_{c}": 100 * (x[k] - truth[k])
                                for k, c in enumerate(cats)
                            },
                        }
                    )
            state, cds = n.update(counted), cds_part(n, counted)
            for name, options_ in versions.items():
                v = n.draws(state, n=1000, seed=seed, **options_)
                s = national_shares(v)
                z = seats(v, n.district_names, seat, other, cds).sum(1)
                low, q1, q3, high = np.quantile(s, [0.05, 0.25, 0.75, 0.95], axis=0)
                zlow, zhigh = np.quantile(z, [0.05, 0.95], axis=0)
                tie = np.random.default_rng(0).random(z.shape) * 0.01
                lead = np.bincount(np.argmax(z + tie, 1), minlength=9) / len(z)
                row = {**at, "method": name}
                for k, c in enumerate(cats):
                    row[f"e_{c}"] = 100 * (s[:, k].mean() - truth[k])
                    row[f"sd_{c}"] = 100 * s[:, k].std()
                    row[f"in90_{c}"] = bool(low[k] <= truth[k] <= high[k])
                    row[f"in50_{c}"] = bool(q1[k] <= truth[k] <= q3[k])
                    if k < 9:
                        row[f"z_{c}"] = z[:, k].mean() - true_seats[k]
                        row[f"zin90_{c}"] = bool(zlow[k] <= true_seats[k] <= zhigh[k])
                row["first"] = lead[first]
                row["other_first"] = np.delete(lead, first).max()
                rows.append(row)
    return rows


def run(
    orders,
    seeds: int,
    fractions=FRACTIONS,
    nights=NIGHTS,
    exits: Optional[str] = None,
    jobs: int = 4,
    **options,
):
    todo = [
        (y, k, list(range(seeds)), fractions, exits, options)
        for k in orders
        for y in nights
    ]
    with ProcessPoolExecutor(jobs) as pool:
        return pd.DataFrame([r for rows in pool.map(_job, todo) for r in rows])


def score(d: pd.DataFrame) -> pd.DataFrame:
    """By method and share counted: error on the big parties and on all eight, how often the 90% and
    50% margins hold, the size of the errors against the margins, and seats in the wrong party.

    Chega and Iniciativa Liberal did not exist in 2015: they are left out of that night.
    """
    out = []
    for (method, f), g in d.groupby(["method", "counted"]):
        errors, hold, half, ratio = [], [], [], []
        for _, r in g.iterrows():
            here = [c for c in CATEGORIES if not (r.year == 2015 and c in ("CH", "IL"))]
            errors.append(
                np.mean([abs(r[f"e_{c}"]) for c in here if c in CATEGORIES[:8]])
            )
            if f"sd_{here[0]}" in g and np.isfinite(r.get("sd_AD", np.nan)):
                hold += [r[f"in90_{c}"] for c in here]
                half += [r[f"in50_{c}"] for c in here]
                ratio += [r[f"e_{c}"] / max(r[f"sd_{c}"], 1e-3) for c in here]
        big = np.mean(
            [max(abs(r[f"e_{c}"]) for c in BIG[int(r.year)]) for _, r in g.iterrows()]
        )
        row = dict(method=method, counted=f, big=big, all=np.mean(errors))
        if hold:
            row.update(
                in90=np.mean(np.array(hold, float)), in50=np.mean(np.array(half, float))
            )
            row["error_over_sd"] = float(np.sqrt(np.mean(np.clip(ratio, -6, 6) ** 2)))
            row["seats"] = (
                g[[f"z_{c}" for c in CATEGORIES[:9]]].abs().sum(axis=1).mean() / 2
            )
            row["seats_in90"] = (
                g[[f"zin90_{c}" for c in ("AD", "PS")]].astype(float).values.mean()
            )
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument(
        "--orders", default="size", help="comma-separated: " + ", ".join(ORDERS)
    )
    a.add_argument("--seeds", type=int, default=2)
    a.add_argument("--fractions", default=None)
    a.add_argument("--nights", default=None)
    a.add_argument(
        "--exit-polls", default=None, help="exit_polls.csv of estimador-data (optional)"
    )
    a.add_argument("--spread", type=float, default=SPREAD)
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--out", default=None)
    a.add_argument("--show", default=None)
    a = a.parse_args()
    pd.set_option("display.width", 160)
    if a.show:
        print(score(pd.read_parquet(a.show)).round(2).to_string(index=False))
        return
    t = time.time()
    numbers = lambda text, kind: tuple(kind(x) for x in text.split(","))
    d = run(
        a.orders.split(","),
        a.seeds,
        numbers(a.fractions, float) if a.fractions else FRACTIONS,
        numbers(a.nights, int) if a.nights else NIGHTS,
        a.exit_polls,
        a.jobs,
        spread=a.spread,
    )
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        d.to_parquet(a.out)
    print(score(d).round(2).to_string(index=False))
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
