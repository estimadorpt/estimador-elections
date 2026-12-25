"""The joint model of one transfer table.

T (K x K) is the true table: rows the earlier vote, columns the later one. Both margins hold exactly
(Sinkhorn on free log-associations). A survey reports how each of its groups splits. It sees

    E = recall(T) * exp(a)[:, None] * exp(b)[None]

summed to its own groups and answers and normalised within each group: rows (what each group of
earlier voters does now) or columns (where each party's voters of today come from). `a` and `b` are
the survey's bias towards an earlier and a later vote. `recall` lets a share of the people who moved
between two parties name today's party as the earlier one, one share per polling house: panels that
asked the same people twice find that a quarter to a half of switching is lost this way (Schoen 2009
for Germany; the Belgian panel of 2009 to 2014, Democratic Audit). The surveys cannot measure that share by
themselves (docs/vote_transfers.md), so its prior carries the panels' range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)  # the totals must hold to more than float32 gives

# The log-associations' prior: a table where people mostly stay, as in both past pairs of
# elections. Centred on no loyalty at all, the fit read every party's loyalty 2 to 3 points too low in invented
# elections and called the difference forgetting (docs/vote_transfers.md).
LOYAL, SD_LINK = 2.5, 2.5
SD_EARLIER = 0.3  # and of a survey's bias towards an earlier vote
SD_LATER = 0.4  # and towards a later one
SAME_HOUSE = 0.5  # how alike the biases of one house's surveys are
# The share of switchers who forget is logistic(LOC + SCALE z), z standard normal: centred on 0.30,
# nine times in ten between 0.14 and 0.53.
FORGET_LOC, FORGET_SCALE = -0.85, 0.6
FORGET_SHARED = 0.7  # how alike the houses' z are: forgetting is mostly the voter's, not the house's
SINKHORN_STEPS = 120


@dataclass
class Survey:
    """One table. `counts` is rows x answers in effective interviews; `groups` (rows x K) and
    `answers` (answers x K) say which categories each row and each answer adds up."""

    name: str
    house: str
    counts: np.ndarray
    groups: np.ndarray
    answers: np.ndarray
    by: str = "row"  # "row": each group adds to 100; "col": each answer does

    def __post_init__(self):
        if self.by not in ("row", "col"):
            raise ValueError(f"{self.name}: by is {self.by!r}, not row or col")


def sinkhorn(links, log_rows, log_cols, steps: int = SINKHORN_STEPS):
    """The table with these log-associations and exactly these margins."""

    def body(uv, _):
        _, v = uv
        u = log_rows - jax.nn.logsumexp(links + v[None], axis=1)
        v = log_cols - jax.nn.logsumexp(links + u[:, None], axis=0)
        return (u, v), None

    start = (jnp.zeros(links.shape[0]), jnp.zeros(links.shape[1]))
    (u, v), _ = jax.lax.scan(body, start, None, length=steps)
    return jnp.exp(links + u[:, None] + v[None])


def recall(table, forget, abstained: int):
    """What people report: `forget` of those who moved between parties name today's as last time's."""
    k = table.shape[0]
    moved = table * (1 - jnp.eye(k))
    moved = moved.at[abstained, :].set(0.0).at[:, abstained].set(0.0)
    return table - forget * moved + jnp.diag(forget * moved.sum(0))


class TransferModel:
    """`rows` and `cols` are the two margins. `cols_seen` (surveys x K) gives each survey its own
    later margin, for polls taken over a year while the parties moved."""

    def __init__(
        self,
        surveys: Sequence[Survey],
        rows: np.ndarray,
        cols: np.ndarray,
        abstained: int,
        memory: bool = True,
        cols_seen: Optional[np.ndarray] = None,
    ):
        if not surveys:
            raise ValueError("no surveys")
        k, n = len(rows), len(surveys)
        self.k, self.memory = k, memory
        self.rows, self.cols = rows / rows.sum(), cols / cols.sum()
        self.houses = sorted({s.house for s in surveys})
        nh = len(self.houses)
        # One rectangular block for all surveys, padded with zeros.
        r = max(s.counts.shape[0] for s in surveys)
        c = max(s.counts.shape[1] for s in surveys)
        counts, groups, answers = np.zeros((n, r, c)), np.zeros((n, r, k)), np.zeros((n, c, k))
        for i, s in enumerate(surveys):
            a, b = s.counts.shape
            counts[i, :a, :b], groups[i, :a], answers[i, :b] = s.counts, s.groups, s.answers
        by_col = jnp.array([s.by == "col" for s in surveys])
        which = np.array([self.houses.index(s.house) for s in surveys])
        house, same = jnp.array(which), which[:, None] == which[None]
        counts, groups, answers = map(jnp.array, (counts, groups, answers))
        log_rows, log_cols = jnp.log(self.rows), jnp.log(self.cols)
        seen = self.cols[None].repeat(n, 0) if cols_seen is None else cols_seen / cols_seen.sum(1, keepdims=True)
        log_seen, cells = jnp.log(jnp.array(seen)), k * k
        alike = jnp.array(np.linalg.inv((1 - FORGET_SHARED) * np.eye(nh) + FORGET_SHARED))
        bias = jnp.array(np.linalg.inv((1 - SAME_HOUSE) * np.eye(n) + SAME_HOUSE * same))
        self.size = cells + 2 * n * k + nh

        def split(x):
            forget = jax.nn.sigmoid(FORGET_SCALE * x[-nh:] + FORGET_LOC) if memory else jnp.zeros(nh)
            a = x[cells : cells + n * k].reshape(n, k)
            b = x[cells + n * k : cells + 2 * n * k].reshape(n, k)
            return x[:cells].reshape(k, k), a, b, forget

        def survey_loglik(table, counts, groups, answers, a, b, forget, col):
            reported = recall(table, forget, abstained) * jnp.exp(a)[:, None] * jnp.exp(b)[None]
            e = groups @ reported @ answers.T
            p = e / jnp.maximum(jnp.where(col, e.sum(0, keepdims=True), e.sum(1, keepdims=True)), 1e-30)
            return (counts * jnp.where(counts > 0, jnp.log(jnp.maximum(p, 1e-12)), 0.0)).sum()

        def loss(x):
            links, a, b, forget = split(x)
            tables = jax.vmap(lambda c: sinkhorn(links, log_rows, c))(log_seen)
            fit = jax.vmap(survey_loglik)(tables, counts, groups, answers, a, b, forget[house], by_col).sum()
            penalty = ((links - LOYAL * jnp.eye(k)) ** 2).sum() / SD_LINK**2
            penalty = penalty + (a * (bias @ a)).sum() / SD_EARLIER**2 + (b * (bias @ b)).sum() / SD_LATER**2
            penalty = penalty + x[-nh:] @ alike @ x[-nh:]
            return 0.5 * penalty - fit

        self._split, self._loss = split, jax.jit(jax.value_and_grad(loss))
        self._hessian = jax.jit(jax.hessian(loss))
        self._table = jax.jit(lambda x: sinkhorn(split(x)[0], log_rows, log_cols))
        self._with_margins = jax.jit(jax.vmap(lambda x, r, c: sinkhorn(split(x)[0], jnp.log(r), jnp.log(c))))

    def fit(self) -> "TransferModel":
        """The most likely table. Raises if the search did not reach a flat point."""
        start = np.zeros(self.size)
        start[: self.k**2] = (np.eye(self.k) * 3.0).ravel()
        out = minimize(
            lambda x: tuple(np.asarray(v, float) for v in self._loss(x)),
            start,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=4000, maxfun=6000, maxcor=40, ftol=1e-12, gtol=1e-5),
        )
        self.x, self.loss = out.x, float(out.fun)
        self.slope = float(np.abs(self._loss(self.x)[1]).max())
        if not np.isfinite(self.loss) or self.slope > 0.05:
            raise RuntimeError(f"the fit did not settle (largest slope {self.slope:.3g})")
        return self

    @property
    def table(self) -> np.ndarray:
        return np.array(self._table(self.x))

    @property
    def forget(self) -> dict:
        """Per house, the share of switchers who name today's party as last time's."""
        return dict(zip(self.houses, np.array(self._split(self.x)[3]).round(3).tolist()))

    def draws(
        self, n: int, rows: Optional[np.ndarray] = None, cols: Optional[np.ndarray] = None, seed: int = 0
    ) -> np.ndarray:
        """`n` tables from the normal approximation at the fit, each on its own margins if given."""
        h = np.array(self._hessian(self.x))
        w, v = np.linalg.eigh((h + h.T) / 2)
        if w.min() <= 0:
            raise RuntimeError("the fit is not at a minimum")
        # The symmetric root: the draws do not depend on the signs or the order the eigenvectors come in,
        # so the same polls give the same margins on any machine.
        root = (v / np.sqrt(w)) @ v.T
        x = self.x + np.random.default_rng(seed).normal(size=(n, self.size)) @ root
        rows = np.repeat(self.rows[None], n, 0) if rows is None else rows / rows.sum(1, keepdims=True)
        cols = np.repeat(self.cols[None], n, 0) if cols is None else cols / cols.sum(1, keepdims=True)
        tables = np.array(self._with_margins(jnp.array(x), jnp.array(rows), jnp.array(cols)))
        off = np.abs(tables.sum(2) - rows).max()
        if not off < 1e-3:
            raise RuntimeError(f"the draws miss a total by {off:.2g}")
        return tables
