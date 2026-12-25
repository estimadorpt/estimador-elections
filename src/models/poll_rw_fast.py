"""The live nowcast's national shares in a tenth of a second.

The random walk of `poll_rw_model.py` with its variances held at what a fitted run found
(`Variances.of_run`). Each poll enters as normal log counts, so the most likely path of opinion is one
sparse least-squares solve instead of 50 minutes of sampling. On the run of 22 December 2026 it gives
the run's mean shares within 0.1 point.

It answers questions that need many fits, such as "what did this poll change?"
(`src/nowcast_context.py`). `possible_shares` draws the paths around the most likely one, for tests that need
margins (`src/evaluation/live_sentences.py`). None of it is ever the published estimate.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from src.models.poll_rw_model import RWData

START_SD = 1.5  # the model's prior on each party's first level
RESULT_CONCENTRATION = (
    20000.0  # RWConfig.result_concentration: the path passes through each result
)
FIXED = 1e-4  # sd of what the model holds exactly: a party that does not exist yet, the sums to zero


@dataclass(frozen=True)
class Variances:
    """What the solve takes as known, one value per party (concentration: one for all polls)."""

    step: np.ndarray  # sd of a week's change in the log-ratio
    house: np.ndarray  # sd of the pollsters' leans
    concentration: float  # of the polls' Dirichlet-multinomial

    @classmethod
    def of_run(cls, run_dir: str) -> "Variances":
        """The posterior means of a `forecast_rw` run, read from its trace."""
        import xarray as xr

        post = xr.open_zarr(os.path.join(run_dir, "trace.zarr"), group="posterior")
        mean = {
            k: np.asarray(post[k].mean(("chain", "draw")).values, float)
            for k in ("sigma_rw", "sigma_house", "concentration_polls")
        }
        return cls(
            mean["sigma_rw"], mean["sigma_house"], float(mean["concentration_polls"])
        )


class _Equations:
    """Weighted linear equations, a block at a time: each row says sum(values * unknowns) = rhs, within sd."""

    def __init__(self) -> None:
        self.size, self.blocks = 0, []

    def add(self, unknowns, values, rhs, sd) -> None:
        unknowns = np.atleast_2d(np.asarray(unknowns, dtype=np.int64))
        m, q = unknowns.shape
        sd = np.broadcast_to(np.asarray(sd, float), (m,))
        rows = np.repeat(np.arange(self.size, self.size + m), q)
        weighted = (
            np.broadcast_to(np.asarray(values, float), (m, q)) / sd[:, None]
        ).ravel()
        self.blocks.append(
            (
                rows,
                unknowns.ravel(),
                weighted,
                np.broadcast_to(np.asarray(rhs, float), (m,)) / sd,
            )
        )
        self.size += m

    def _normal(self, n: int) -> Tuple[sp.csc_matrix, np.ndarray]:
        rows, cols, values, rhs = (np.concatenate(x) for x in zip(*self.blocks))
        a = sp.csr_matrix((values, (rows, cols)), shape=(self.size, n))
        return (a.T @ a + sp.eye(n) * 1e-10).tocsc(), a.T @ rhs

    def solve(self, n: int) -> np.ndarray:
        return sla.spsolve(*self._normal(n))

    def some(self, n: int, wanted: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The likeliest value of a few of the unknowns, and their covariance."""
        precision, rhs = self._normal(n)
        solved = sla.splu(precision)
        one_each = np.zeros((n, len(wanted)))
        one_each[wanted, np.arange(len(wanted))] = 1.0
        return solved.solve(rhs)[wanted], solved.solve(one_each)[wanted]


def _to_shares(level: np.ndarray, exists: np.ndarray) -> np.ndarray:
    """Log-ratios to shares among the parties that exist (last axis: the parties)."""
    weight = np.where(exists, np.exp(level - level.max(-1, keepdims=True)), 0.0)
    return weight / weight.sum(-1, keepdims=True)


def national_shares(data: RWData, v: Variances, reference: str = "all") -> np.ndarray:
    """(P,) shares on the target date, summing to 1. `reference` as in `_equations`."""
    return likely_path(data, v, reference)[-1]


def likely_path(data: RWData, v: Variances, reference: str = "all") -> np.ndarray:
    """(T, P) shares in every week of the grid, on the most likely path."""
    eq, opinion, n = _equations(data, v, reference)
    return _to_shares(eq.solve(n)[opinion], data.exists)


def possible_shares(
    data: RWData,
    v: Variances,
    weeks: Sequence[int],
    size: int,
    rng: np.random.Generator,
    reference: str = "all",
) -> np.ndarray:
    """(size, weeks, P) shares in a few weeks of the grid, each draw one possible path through all of them."""
    eq, opinion, n = _equations(data, v, reference)
    weeks = np.asarray(weeks)
    level, covariance = eq.some(n, opinion[weeks].ravel())
    factor = np.linalg.cholesky(
        (covariance + covariance.T) / 2 + 1e-12 * np.eye(level.size)
    )
    paths = level + rng.normal(size=(size, level.size)) @ factor.T
    return _to_shares(paths.reshape(size, len(weeks), -1), data.exists[weeks])


def _equations(
    data: RWData, v: Variances, reference: str
) -> Tuple[_Equations, np.ndarray, int]:
    """The model as equations, where the opinion of each week and party stands, and how many unknowns there are.

    reference: the firms whose leans for a party add up to zero. "all", as the model has it, counts
    every firm of the last 17 years; "measured" counts only those that ever reported that party.
    """
    T, P = data.exists.shape
    J, N, R = len(data.pollsters), len(data.poll_t), len(data.result_t)
    # The unknowns, in order: opinion by week and party, leans by firm and party, and one level for
    # each poll and each result (only the ratios between parties say anything).
    opinion = np.arange(T * P).reshape(T, P)
    lean = T * P + np.arange(J * P).reshape(J, P)
    poll_level = T * P + J * P + np.arange(N)
    result_level = (
        poll_level[-1] + 1 + np.arange(R) if N else T * P + J * P + np.arange(R)
    )
    eq = _Equations()

    eq.add(opinion[0][:, None], 1.0, 0.0, START_SD)
    steps = np.stack([opinion[1:].ravel(), opinion[:-1].ravel()], axis=1)
    eq.add(
        steps,
        [1.0, -1.0],
        0.0,
        np.where(data.exists[1:], v.step[None, :], FIXED).ravel(),
    )

    n = data.poll_counts.sum(1)
    spread = (n + v.concentration) / (
        1 + v.concentration
    )  # how much noisier than a plain sample
    i, p = np.nonzero(data.poll_counts > 0)
    count = data.poll_counts[i, p]
    cells = np.stack(
        [opinion[data.poll_t[i], p], lean[data.poll_pollster[i], p], poll_level[i]],
        axis=1,
    )
    eq.add(cells, 1.0, np.log(count), np.sqrt(spread[i] / count))

    if R:
        r, p = np.nonzero(data.result_counts > 0)
        share = data.result_counts[r, p] / data.result_counts.sum(1)[r]
        eq.add(
            np.stack([opinion[data.result_t[r], p], result_level[r]], axis=1),
            1.0,
            np.log(share),
            1 / np.sqrt(RESULT_CONCENTRATION * share),
        )

    eq.add(lean.reshape(-1, 1), 1.0, 0.0, np.tile(v.house, J))
    eq.add(lean, 1 / v.house[None, :], 0.0, FIXED * 10)
    if reference == "all":
        counted = np.ones((J, P))
    elif reference == "measured":
        counted = np.zeros((J, P))
        np.add.at(counted, data.poll_pollster, data.poll_counts > 0)
        counted = (counted > 0).astype(float)
    else:
        raise ValueError(f"unknown reference {reference!r}")
    eq.add(lean.T, counted.T, 0.0, FIXED)

    return eq, opinion, T * P + J * P + N + R
