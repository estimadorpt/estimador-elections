"""Polls and every parish's results in one fit, with what the census says of each parish.

Every parish has a table of its own. Its links are the country's, changed by its município and by its
census figures; its later vote is likely or not given its earlier one, and the surveys see the sum of
the parishes' tables with the bias and the memory error of `TransferModel`. The links also have a part
that only the surveys and the prior inform: what results by place cannot show.

By itself this did no better than `pairs.with_parishes` on New Zealand's true counts. The two misplace
different votes, though, and halfway between them (`halfway`) did better than either there, on invented
elections over Portugal's parishes, and on surveys left out (docs/vote_transfers.md). The model is
Greiner and Quinn's (2010), with places that weigh little and a census: thousands of parishes
otherwise outvote a few surveys and pull the table towards loyalty.
"""

from __future__ import annotations

import csv
import os
from typing import List, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from scipy.optimize import minimize

from .model import (
    FORGET_LOC,
    FORGET_SCALE,
    FORGET_SHARED,
    LOYAL,
    SAME_HOUSE,
    SD_EARLIER,
    SD_LATER,
    SD_LINK,
    Survey,
    recall,
)
from .night import fit_totals
from .results import DATA

CENSUS = os.path.join(DATA, "parish_census_components.csv")
# Changes of the links, as sd of the logarithm. Chosen on New Zealand's 2005 and 2014 elections, all but
# SD_CENSUS: that test has no census figures, so its size is a guess, tried on invented Portuguese elections.
SD_TOWN = 0.3  # how much a later vote draws in one município, from every earlier vote
SD_TOWN_LINK = 0.2  # and from one earlier vote
SD_CENSUS = 0.2  # per standard deviation of a census component
SD_UNSEEN = 1.0  # what results by place cannot show
PLACES_COUNT = 0.05  # how much a parish's result counts beside an interview
LOG_CONCENTRATION, SD_CONCENTRATION = 5.0, 2.0  # how alike two parishes with the same links vote
STEPS, MAX_ITERATIONS = 12, 2000


def census_of(codes: Sequence[str], path: str = CENSUS) -> np.ndarray:
    """The census components of each parish, in the order asked."""
    with open(path, encoding="utf-8") as f:
        rows = {r[0]: r[1:] for r in list(csv.reader(f))[1:]}
    missing = [c for c in codes if c not in rows]
    if missing:
        raise ValueError(f"no census figures for {len(missing)} parishes, such as {missing[0]}")
    return np.array([rows[c] for c in codes], float)


def _fit_all(links, earlier, later, steps):
    """Every parish's links fitted to its two totals."""
    v = jnp.ones_like(later)
    for _ in range(steps):
        u = earlier / jnp.maximum(jnp.einsum("pkj,pj->pk", links, v), 1e-200)
        v = later / jnp.maximum(jnp.einsum("pkj,pk->pj", links, u), 1e-200)
    return u[:, :, None] * links * v[:, None, :]


def parish_table(
    surveys: List[Survey],
    town: np.ndarray,
    earlier: np.ndarray,
    later: np.ndarray,
    census: np.ndarray,
    abstained: int,
) -> np.ndarray:
    """The country's table (shares of the roll) as the sum of the parishes' tables.

    `earlier` and `later` are parishes x K people, each parish with the same roll in both; `town` numbers
    its município and `census` holds its standardised figures; `abstained` is the group of non-voters.
    """
    k, towns, n = earlier.shape[1], town.max() + 1, len(surveys)
    houses = sorted({s.house for s in surveys})
    house = np.array([houses.index(s.house) for s in surveys])
    height, width = (max(s.counts.shape[i] for s in surveys) for i in (0, 1))
    counts, groups, answers = np.zeros((n, height, width)), np.zeros((n, height, k)), np.zeros((n, width, k))
    for i, s in enumerate(surveys):
        a, b = s.counts.shape
        counts[i, :a, :b], groups[i, :a], answers[i, :b] = s.counts, s.groups, s.answers
    by_col = jnp.array([s.by == "col" for s in surveys])
    same = house[:, None] == house[None]
    alike = jnp.array(np.linalg.inv((1 - SAME_HOUSE) * np.eye(n) + SAME_HOUSE * same))
    alike_memory = jnp.array(np.linalg.inv((1 - FORGET_SHARED) * np.eye(len(houses)) + FORGET_SHARED))
    roll = earlier.sum(1)
    x, y, people = jnp.array(earlier), jnp.array(later), jnp.array(roll)
    share, z = jnp.array(earlier / roll[:, None]), jnp.array(census)
    start = jnp.log(jnp.array(later.sum(0) / later.sum())) + LOYAL * jnp.eye(k)
    shapes = {
        "links": (k, k),
        "town": (towns, k),
        "town_links": (towns, k, k),
        "census": (census.shape[1], k, k),
        "unseen": (k, k),
        "concentration": (),
        "earlier": (n, k),
        "later": (n, k),
        "forget": (len(houses),),
    }
    ends = np.cumsum([int(np.prod(s)) for s in shapes.values()])

    def split(v):
        return {name: part.reshape(shapes[name]) for name, part in zip(shapes, jnp.split(v, ends[:-1]))}

    def chances(p):
        links = start + SD_LINK * p["links"] + SD_TOWN * p["town"][town][:, None, :]
        links = links + SD_TOWN_LINK * p["town_links"][town]
        return jax.nn.softmax(links + SD_CENSUS * jnp.einsum("pq,qij->pij", z, p["census"]), -1)

    def places_loglik(p, chance):
        alpha = jnp.exp(LOG_CONCENTRATION + p["concentration"]) * jnp.einsum("pk,pkj->pj", share, chance) + 1e-6
        total = alpha.sum(1)
        return (gammaln(total) - gammaln(total + people) + (gammaln(alpha + y) - gammaln(alpha)).sum(1)).sum()

    def survey_loglik(table, count, group, answer, a, b, forget, col):
        seen = group @ (recall(table, forget, abstained) * jnp.exp(a)[:, None] * jnp.exp(b)[None]) @ answer.T
        total = jnp.where(col, seen.sum(0, keepdims=True), seen.sum(1, keepdims=True))
        logs = jnp.log(jnp.maximum(seen / jnp.maximum(total, 1e-30), 1e-12))
        return (count * jnp.where(count > 0, logs, 0.0)).sum()

    def country(p, chance, steps):
        table = _fit_all(chance * jnp.exp(SD_UNSEEN * p["unseen"]), x, y, steps).sum(0)
        return table / table.sum()

    def loss(v):
        p = split(v)
        chance = chances(p)
        prior = sum((p[name] ** 2).sum() for name in ("links", "town", "town_links", "census", "unseen"))
        prior += (p["concentration"] / SD_CONCENTRATION) ** 2
        prior += (p["earlier"] * (alike @ p["earlier"])).sum() / SD_EARLIER**2
        prior += (p["later"] * (alike @ p["later"])).sum() / SD_LATER**2
        prior += p["forget"] @ alike_memory @ p["forget"]
        forget = jax.nn.sigmoid(FORGET_SCALE * p["forget"] + FORGET_LOC)[house]
        seen = jax.vmap(survey_loglik, (None, 0, 0, 0, 0, 0, 0, 0))(
            country(p, chance, STEPS), counts, groups, answers, p["earlier"], p["later"], forget, by_col
        )
        return 0.5 * prior - seen.sum() - PLACES_COUNT * places_loglik(p, chance)

    step = jax.jit(jax.value_and_grad(loss))
    fit = minimize(
        lambda v: tuple(np.asarray(part, float) for part in step(v)),
        np.zeros(ends[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": MAX_ITERATIONS, "maxfun": 2 * MAX_ITERATIONS, "maxcor": 30, "ftol": 1e-10, "gtol": 1e-2},
    )
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"the parishes' model did not settle: {fit.message}")
    p = split(jnp.array(fit.x))
    return np.asarray(country(p, chances(p), 60), float)


def halfway(one: np.ndarray, other: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The table halfway between two (their geometric mean), on the totals `rows` and `cols`."""
    table = fit_totals(np.sqrt(one * other), rows, cols)
    return table / table.sum()
