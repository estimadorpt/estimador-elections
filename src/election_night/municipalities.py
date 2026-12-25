"""The vote in each municipality, before any vote is counted.

    python -m src.election_night.municipalities --check              # replay five past elections
    python -m src.election_night.municipalities --web ../estimador-web

The estimate of the country goes to the parishes by the rule of the election night (expected.py), and
what no poll can see, how each place departs from that rule, by its links (covariance.py): a
municipality shares part of its surprise with its neighbours, its district and places like it. The
variances are the ones past elections gave, with nothing added: before any count the margins hold as
often as they say (`check`), so the wider ones of the night (projection.SPREAD) are not needed.

`--web` writes `legislative-nowcast/municipalities.json` from the seat draws the website already has;
the daily job writes it with the rest of the estimate (src/export_nowcast_web.py).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .covariance import OUTPUTS, Parishes, history, links, shared_links
from .expected import NEW, swing
from .learn import correlation, variances
from .parishes import (
    _NOT_LISTS,
    CATEGORIES,
    PARTIES,
    K,
    Transition,
    _lists,
    column_of,
    upcoming,
)
from .projection import CARRY_SD, OTHER_ERROR, UNPOLLED_ERROR

LISTS = PARTIES + ["OTH"]
POLLING_ERROR = 0.14  # of a party's share, on the log scale: the live estimate's own
FILE = "municipalities.json"
SHOWN_OTHER = 0.05  # another list is shown by name from this share of a municipality
# A list with a home of its own (JPP in Madeira) does not follow the small lists of the rest of the
# country. From one election to the next, 2015 to 2025, its share of a municipality moved by 2.2 points
# with the whole region and by 1.1 more of the place's own (standard deviations about no change).
HOME_LIST_SD = (0.022, 0.011)


@lru_cache(maxsize=None)
def other_lists(year: int) -> pd.DataFrame:
    """By municipality: the largest of the lists that are not among the eight, its share of all votes
    cast there, and the part of the 'other lists' votes that it holds."""
    d = _lists(year)
    names = [c for c in d.columns if c not in _NOT_LISTS and column_of(c) is None]
    mun = d.index.str[:4]
    v = d[names].apply(pd.to_numeric, errors="coerce").fillna(0).groupby(mun).sum()
    cast = pd.to_numeric(d.number_voters, errors="coerce").groupby(mun).sum()
    return pd.DataFrame(
        {
            "name": v.idxmax(axis=1),
            "share": v.max(axis=1) / cast,
            "part": v.max(axis=1) / v.sum(axis=1).clip(lower=1),
        }
    )


def with_the_rest(polled: np.ndarray, before: np.ndarray, seed: int = 0) -> np.ndarray:
    """Shares of all votes cast from shares among the eight parties (n, 8): other lists, and blank and
    null votes, stay where they were at the last election, give or take a third."""
    r = np.random.default_rng(1000 + seed)
    rest = before[8:] * np.exp(OTHER_ERROR * r.normal(size=(len(polled), 2)))
    polled = polled / polled.sum(1, keepdims=True)
    return np.column_stack([polled * (1 - rest.sum(1, keepdims=True)), rest])


class Municipalities:
    """`national` is the centre of the estimate: shares of all votes cast, by category."""

    def __init__(self, t: Transition, national: np.ndarray, spread: float = 1.0):
        self.p = p = Parishes(t, national)
        self.codes, self.at = np.unique(t.municipality, return_inverse=True)
        n, m = len(p), len(self.codes)
        self.voters = np.bincount(self.at, p.voters, m)
        self.into = np.zeros((m, n))
        self.into[self.at, np.arange(n)] = p.voters / self.voters[self.at]
        self.together = np.linalg.cholesky(
            correlation(t.second)[:K, :K] + 1e-9 * np.eye(K)
        )
        self.roots = self._roots(spread)
        # Where another list is large enough to be named: its last share, and its part of the others.
        other = other_lists(t.first).reindex(self.codes)
        self.home = np.flatnonzero((other.share >= SHOWN_OTHER).values)
        self.home_share, self.home_part = other[["share", "part"]].values[self.home].T

    def _roots(self, spread: float) -> List[np.ndarray]:
        """For each category, a square root of the covariance between municipalities of what their
        shares do beyond the rule, once the country's result is known: it adds up to nothing.
        """
        p, i = self.p, np.arange(len(self.p))
        learned = variances(p.t.second)
        shared, (past, latest) = shared_links(p, i), history(p)
        few = 1 / (4 * np.clip(p.voters, 20, None))  # the luck of few voters
        w = self.voters / self.voters.sum()
        out = []
        for k in range(K):
            v = learned[OUTPUTS[k]]
            total = np.zeros((len(p), len(p)))
            for name, m in links(p, k, i, shared, past, latest).items():
                total += spread * v[name] * m
            total[np.diag_indices(len(p))] += spread * v["parish"] + v["sampling"] * few
            root = np.clip(np.sqrt(p.expected[:, k]) + p.shift[:, k], 0, None)
            a = self.into * (2 * root)
            c = a @ total @ a.T
            country = c @ w
            c -= np.outer(country, country) / max(w @ country, 1e-15)
            e, q = np.linalg.eigh((c + c.T) / 2)
            out.append((q * np.sqrt(np.clip(e, 0, None))) @ q.T)
        return out

    def draws(self, national: np.ndarray, seed: int = 0) -> np.ndarray:
        """Shares by municipality for each national result: (n, 10) -> (n, municipalities, 10)."""
        p, r = self.p, np.random.default_rng(seed)
        n, m = len(national), len(self.codes)
        x = np.empty((n, m, K))
        moves = np.flatnonzero(np.abs(p.carried).sum(0) > 0)
        slope = CARRY_SD * r.normal(size=(n, K))
        for s in range(n):
            share = swing(national[s], p.national0, p.share0)
            for k in moves:
                shift = p.shift[:, k] + slope[s, k] * p.carried[:, k]
                share[:, k] = np.clip(np.sqrt(share[:, k]) + shift, 0.005, None) ** 2
            x[s] = self.into @ (share / share.sum(1, keepdims=True))
        z = np.einsum("ab,nbm->nam", self.together, r.normal(size=(n, K, m)))
        for k in range(K):
            x[:, :, k] += z[:, k] @ self.roots[k]
        x = np.clip(x, 0, None)
        x /= x.sum(-1, keepdims=True)
        return self._home_lists(x, r)

    def _home_lists(self, x: np.ndarray, r: np.random.Generator) -> np.ndarray:
        """The same, where a list is at home: it keeps its last share, give or take what such a share has
        moved between elections, and the others divide the rest as they did."""
        if len(self.home) == 0:
            return x
        n, oth = len(x), CATEGORIES.index("OTH")
        region, own = HOME_LIST_SD
        moved = region * r.normal(size=(n, 1)) + own * r.normal(
            size=(n, len(self.home))
        )
        others = np.clip(self.home_share + moved, 0, None) / self.home_part
        here = x[:, self.home]
        here[:, :, oth] = 0
        here *= ((1 - others) / here.sum(-1))[:, :, None]
        here[:, :, oth] = others
        x[:, self.home] = here
        return x


def first(x: np.ndarray, part: np.ndarray) -> np.ndarray:
    """Which list comes first in each draw and municipality; the 'other lists' stand with their
    largest one."""
    lists = x[:, :, : len(LISTS)].copy()
    lists[:, :, -1] *= part
    return lists.argmax(-1)


# --- today's estimate --------------------------------------------------------------------------


def tenths(x: np.ndarray) -> List[int]:
    return [int(v) for v in np.round(1000 * np.asarray(x))]


def estimate(polled: np.ndarray, parties: List[str], seed: int = 0) -> dict:
    """The file the website reads, from draws of the national shares among the eight parties."""
    t = upcoming()
    polled = np.asarray(polled, float)[:, [parties.index(q) for q in PARTIES]]
    before = t.votes0.sum(0) / t.votes0.sum()
    national = with_the_rest(polled, before, seed)
    places = Municipalities(t, national.mean(0))
    x = places.draws(national, seed)
    other = other_lists(t.first).reindex(places.codes)
    winner = first(x, other.part.values)
    x[:, :, 8] *= other.part.values
    chance = np.stack([(winner == k).mean(0) for k in range(len(LISTS))], 1)
    low, high = np.quantile(x, [0.05, 0.95], axis=0)
    mean = x.mean(0)
    held = np.stack([(winner == k).sum(1) for k in range(len(LISTS))], 1)
    likeliest = np.bincount(chance.argmax(1), minlength=len(LISTS))
    country_low, country_high = np.quantile(national, [0.05, 0.95], axis=0)
    return {
        "schema": 1,
        "base": "all votes cast, blank and null included, without the emigration circles",
        "unit": "tenths of a percentage point",
        "lists": LISTS,
        "draws": len(x),
        "country": {
            "share": tenths(national.mean(0)[: len(PARTIES)]),
            "low": tenths(country_low[: len(PARTIES)]),
            "high": tenths(country_high[: len(PARTIES)]),
        },
        "firsts": {
            name: {
                "likeliest": int(likeliest[k]),
                "low": int(np.quantile(held[:, k], 0.05)),
                "high": int(np.quantile(held[:, k], 0.95)),
            }
            for k, name in enumerate(LISTS)
            if likeliest[k] or held[:, k].mean() >= 0.5
        },
        "places": {
            code: {
                "share": tenths(mean[i, : len(LISTS)]),
                "low": tenths(low[i, : len(LISTS)]),
                "high": tenths(high[i, : len(LISTS)]),
                "first": {
                    LISTS[k]: round(float(chance[i, k]), 3)
                    for k in np.argsort(-chance[i])
                    if chance[i, k] >= 0.0005
                },
            }
            for i, code in enumerate(places.codes)
        },
    }


# --- past elections ----------------------------------------------------------------------------


def _past(a: Tuple[int, int, float]) -> Tuple[dict, pd.DataFrame]:
    from .parishes import PAIRS, transition
    from .replay import polls_before

    year, n, spread = a
    t = transition(next(x for x, y in PAIRS if y == year), year)
    before = t.votes0.sum(0) / t.votes0.sum()
    polls = np.array([polls_before(year).get(q, 0.0) for q in PARTIES], float)
    r = np.random.default_rng(year)
    # a party the polls did not measure: 1% if it stood last time, with a wide margin
    unknown = polls < 0.05
    polls[unknown] = np.where(before[:8][unknown] < NEW, 0.0, 1.0)
    error = np.where(unknown, UNPOLLED_ERROR, POLLING_ERROR)
    national = with_the_rest(polls * np.exp(error * r.normal(size=(n, 8))), before)
    places = Municipalities(t, national.mean(0), spread)
    x = places.draws(national)
    m = len(places.codes)
    votes = np.stack([np.bincount(places.at, t.votes1[:, k], m) for k in range(K)], 1)
    truth = votes / votes.sum(1, keepdims=True)
    votes0 = np.stack([np.bincount(places.at, t.votes0[:, k], m) for k in range(K)], 1)
    part = other_lists(t.first).part.reindex(places.codes).fillna(0).values
    winner = first(x, part)
    chance = np.stack([(winner == k).mean(0) for k in range(len(LISTS))], 1)
    real = first(
        truth[None], other_lists(year).part.reindex(places.codes).fillna(0).values
    )[0]
    last = first((votes0 / votes0.sum(1, keepdims=True))[None], part)[0]
    low, q1, q3, high = np.quantile(x, [0.05, 0.25, 0.75, 0.95], axis=0)
    seen = truth[:, :8] > 0.05
    inside = lambda a, b: ((truth >= a) & (truth <= b))[:, :8][seen].mean()
    row = {
        "year": year,
        "error": 100 * np.abs(x.mean(0) - truth)[:, :8][seen].mean(),
        "in90": inside(low, high),
        "in50": inside(q1, q3),
        "right": (chance.argmax(1) == real).mean(),
        "same as last": (last == real).mean(),
        "of a changed place": (chance.argmax(1) == real)[last != real].mean(),
    }
    return row, pd.DataFrame(
        {"year": year, "chance": chance.max(1), "right": chance.argmax(1) == real}
    )


def check(n: int = 1500, spread: float = 1.0, jobs: int = 3) -> None:
    """Replays the elections of 2015 to 2025 with the polls of two days before and links learned from
    earlier elections: how far the estimate was, and whether margins and chances held.
    """
    years = (2015, 2019, 2022, 2024, 2025)
    with ProcessPoolExecutor(jobs) as pool:
        got = list(pool.map(_past, [(y, n, spread) for y in years]))
    rows = pd.DataFrame([a for a, _ in got]).set_index("year")
    rows.loc["mean"] = rows.mean()
    print(rows.round(2).to_string())
    d = pd.concat([b for _, b in got])
    d["said"] = pd.cut(d.chance, [0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97, 1])
    print(
        d.groupby("said", observed=True)
        .agg(
            places=("right", "size"), chance=("chance", "mean"), came=("right", "mean")
        )
        .round(2)
        .to_string()
    )


def votes_on_the_website(web: str) -> Tuple[np.ndarray, List[str]]:
    """The national draws behind the published seats: one row a draw of the model, four times over, so
    that the luck of the simulation does not decide the closest places."""
    path = os.path.join(
        web,
        "data/build-only/elections/legislative-nowcast/seat_forecast_simulations.json",
    )
    with open(path, encoding="utf-8") as f:
        rows = {r["original_sample_id"]: r["vote"] for r in json.load(f)}
    d = pd.DataFrame([rows[i] for i in sorted(rows)])
    return np.tile(d.values, (4, 1)), list(d.columns)


def main(argv: Optional[list] = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--web", help="an estimador-web checkout: write today's estimate")
    a.add_argument("--check", action="store_true", help="replay five past elections")
    a.add_argument("--spread", type=float, default=1.0)
    a = a.parse_args(argv)
    if a.check:
        check(spread=a.spread)
    if a.web:
        start = time.time()
        folder = os.path.join(a.web, "public/data/elections/legislative-nowcast")
        with open(os.path.join(folder, "nowcast.json"), encoding="utf-8") as f:
            run = json.load(f)["run"]
        out = estimate(*votes_on_the_website(a.web))
        out = {"run": {k: run[k] for k in ("id", "as_of", "last_poll")}, **out}
        with open(os.path.join(folder, FILE), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
        print(json.dumps(out["firsts"]), f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
