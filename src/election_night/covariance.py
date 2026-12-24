"""How a surprise in one parish travels to others.

The surprise is the difference between the square roots of the share counted and the share expected:
on that scale the luck of who happens to live in a small parish has the same size for every party,
1 / (4 x votes). What is left has structure, and this module writes it as a sum of links between
parishes, each with a variance learned from past elections (learn.py):

    national     the same surprise everywhere (polls that missed)
    traits       a slope on the parish's size, past turnout, past vote, schooling, other census traits
    history      a slope on how the parish departed from expectation at earlier elections
    places       the same district, the same municipality, distance (25 and 100 km)
    kind         parishes of a similar kind, wherever they are

Traits are centred on the average voter, so a slope never says anything about the national total.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .expected import NEW, carried, swing
from .parishes import CATEGORIES, PAIRS, PARTIES, K, Transition, crosswalk, transition

OUTPUTS = CATEGORIES + ["TURNOUT"]
LINKS = [
    "hist",
    "last",
    "size",
    "turn",
    "own",
    "past",
    "pc1",
    "edu",
    "census",
    "sq",
    "dis",
    "mun",
    "sp25",
    "sp100",
    "kind",
]
COMPONENTS = 12  # census components kept
TURNOUT_RANGE = (0.05, 0.97)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, *TURNOUT_RANGE)
    return np.log(p / (1 - p))


def standard(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Unit spread across parishes, zero at the average voter."""
    x = np.asarray(x, float)
    s = x.std(0)
    return (x - (x * weight[:, None]).sum(0) / weight.sum()) / np.where(s > 0, s, 1)


class Parishes:
    """A transition with its expected result and the parish traits the links are made of.

    national: the shares to expect in the country now (the polls); None uses the result itself, which
    only learn.py may do, since it looks for what is left once the national result is known.
    """

    def __init__(self, t: Transition, national: Optional[np.ndarray] = None):
        self.t = t
        cast0, cast1 = t.votes0.sum(1), t.votes1.sum(1)
        self.cast0, self.cast1 = cast0, cast1
        self.share0 = t.votes0 / cast0[:, None]
        self.national0 = t.votes0.sum(0) / cast0.sum()
        self.national = (
            t.votes1.sum(0) / cast1.sum()
            if national is None
            else np.asarray(national, float)
        )
        self.expected = swing(self.national, self.national0, self.share0)
        self.turnout0 = cast0 / t.registered0
        self.voters = t.registered1 * np.clip(
            self.turnout0, *TURNOUT_RANGE
        )  # expected voters
        local, slopes = carried(t)
        self.carried, self.shift = local, local * slopes

        w = self.voters
        self.past = standard(np.sqrt(self.share0[:, :9]), w)
        self.size = standard(np.log(np.clip(t.registered1, 30, None))[:, None], w)
        self.turn = standard(logit(self.turnout0)[:, None], w)
        higher = [c for c in t.traits.columns if c.startswith("edu:5")]
        self.edu = standard(t.traits[higher].sum(axis=1).values[:, None], w)
        z = standard(t.traits.values, w)
        vt = np.linalg.svd(
            z * np.sqrt(cast0 / cast0.mean())[:, None], full_matrices=False
        )[2]
        self.census = standard(z @ vt[:COMPONENTS].T, w)

    def __len__(self) -> int:
        return len(self.t)

    def surprise(self) -> np.ndarray:
        """Result minus expectation by parish: ten categories (square roots) and turnout (logit)."""
        shares = (
            np.sqrt(self.t.votes1 / self.cast1[:, None])
            - np.sqrt(self.expected)
            - self.shift
        )
        turnout = logit(self.cast1 / self.t.registered1) - logit(self.turnout0)
        return np.column_stack([shares, turnout])

    def own(self, k: int) -> np.ndarray:
        """The party's own past share (for turnout, past turnout)."""
        if k >= K:
            return self.turn
        if self.national0[k] <= NEW:
            return np.zeros((len(self), 1))
        return standard(np.sqrt(self.share0[:, [k]]), self.voters)

    def noise(self, k: int, i: np.ndarray) -> np.ndarray:
        """Variance of the surprise that comes only from few people voting."""
        if k < K:
            return 1 / (4 * np.clip(self.cast1[i], 20, None))
        p = np.clip(self.cast1[i] / self.t.registered1[i], *TURNOUT_RANGE)
        return 1 / np.clip(self.cast1[i] * (1 - p), 10, None)


# --- earlier surprises -------------------------------------------------------------------------


def _earlier_surprises(first: int, second: int, _cache: dict = {}) -> np.ndarray:
    if (first, second) not in _cache:
        p = Parishes(transition(first, second))
        _cache[first, second] = (p.t.codes, p.surprise()[:, :K])
    return _cache[first, second]


def history(p: Parishes) -> tuple[np.ndarray, Dict[int, int]]:
    """Each party's surprise at every earlier election, by parish, and the column of its latest one.

    A small parish's surprise is mostly luck, so it is pulled towards its municipality's.
    """
    t, columns, latest = p.t, [], {}
    for first, second in PAIRS:
        if second >= t.second:
            continue
        codes, s = _earlier_surprises(first, second)
        where = t.codes
        if second <= 2015 and t.second > 2015:
            where = crosswalk()[1].reindex(t.codes).values
        at = codes.get_indexer(where)
        s = np.where(at[:, None] >= 0, s[at], 0.0)
        mun = np.unique(t.municipality, return_inverse=True)[1]
        total = np.bincount(mun, p.cast0)
        around = (
            np.column_stack([np.bincount(mun, p.cast0 * s[:, k]) for k in range(K)])
            / total[:, None]
        )
        trust = (p.cast0 / (p.cast0 + 800))[:, None]
        s = trust * s + (1 - trust) * around[mun]
        for k in range(len(PARTIES)):
            if np.abs(s[:, k]).sum() > 0:
                latest[k] = len(columns)
                columns.append(s[:, k])
    if not columns:
        return np.zeros((len(p), 1)), {}
    return standard(np.column_stack(columns), p.voters), latest


# --- links -------------------------------------------------------------------------------------


def shared_links(p: Parishes, i: np.ndarray) -> Dict[str, np.ndarray]:
    """The links that are the same for every party, between the parishes `i`."""
    slope = lambda x: x[i] @ x[i].T / x.shape[1]
    place = p.t.place[i]
    distance = np.sqrt(((place[:, None] - place[None]) ** 2).sum(-1))
    kind = np.column_stack(
        [p.past[i][:, :8] / np.sqrt(8), p.census[i][:, :8] / np.sqrt(8), p.size[i]]
    )
    norm = (kind**2).sum(1)
    apart = np.clip(norm[:, None] + norm[None] - 2 * kind @ kind.T, 0, None)
    same = lambda label: (label[i][:, None] == label[i][None]).astype(float)
    return {
        "size": slope(p.size),
        "turn": slope(p.turn),
        "past": slope(p.past),
        "pc1": slope(p.census[:, :1]),
        "edu": slope(p.edu),
        "census": slope(p.census[:, 1:]),
        "dis": same(p.t.district),
        "mun": same(p.t.municipality),
        "sp25": np.exp(-distance / 25),
        "sp100": np.exp(-distance / 100),
        "kind": np.exp(-apart / 2),
    }


def links(
    p: Parishes,
    k: int,
    i: np.ndarray,
    shared: Dict[str, np.ndarray],
    past: np.ndarray,
    latest: Dict[int, int],
):
    """All links for output `k` between the parishes `i`, by name."""
    own = p.own(k)
    w = p.voters
    bend = np.column_stack([p.edu[:, 0], p.size[:, 0], own[:, 0]]) ** 2
    bend = bend - (bend * w[:, None]).sum(0) / w.sum()
    out = {**shared, "own": own[i] @ own[i].T, "sq": bend[i] @ bend[i].T / 3}
    if p.t.second > 2011:
        out["hist"] = past[i] @ past[i].T / past.shape[1]
        last = past[i][:, [latest[k]]] if k in latest else np.zeros((len(i), 1))
        out["last"] = last @ last.T
    return out
