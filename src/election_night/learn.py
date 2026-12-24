"""Learn, from six past pairs of elections, how strongly surprises are shared between parishes.

    python -m src.election_night.learn            # writes data/election_night/links.json

For every pair and every output the variances of the links (covariance.py) are found by maximum
likelihood on a sample of parishes, the national result taken as known. The file also keeps how the
parties' surprises move together, from the averages of each municipality.

A projection for one election uses only the pairs that ended before it (`variances`, `correlation`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import Dict, List

import numpy as np
import scipy.linalg as sl
from scipy.optimize import minimize

from .covariance import LINKS, OUTPUTS, Parishes, history, links, shared_links
from .expected import NEW
from .parishes import INPUTS, PAIRS, K, transition

FILE = os.path.join(INPUTS, "links.json")
SAMPLE = 1000
POOL = 50.0  # elections' worth of weight given to the average of all parties


def fit(
    p: Parishes, k: int, i: np.ndarray, past: np.ndarray, latest: Dict[int, int]
) -> dict:
    """Variances of the links for output `k` from the parishes `i`, by maximum likelihood."""
    y = p.surprise()[i, k]
    named = {
        "one": np.ones((len(i), len(i))),
        **links(p, k, i, shared_links(p, i), past, latest),
    }
    names, mats, noise, n = list(named), list(named.values()), p.noise(k, i), len(i)
    v = y.var()
    start = np.log(np.r_[np.full(len(mats), v / len(mats)), v / 3, 1.5])
    low = np.log(np.r_[np.full(len(mats) + 1, v * 1e-5), 1.0])
    high = np.log(np.r_[np.full(len(mats) + 1, v * 20), 30])

    def loss(x):
        t = np.exp(x)
        c = sum(ti * m for ti, m in zip(t, mats))
        c[np.diag_indices(n)] += t[-2] + t[-1] * noise
        chol = sl.cholesky(c, lower=True, check_finite=False)
        a = sl.cho_solve((chol, True), y, check_finite=False)
        inv = sl.lapack.dpotri(chol, lower=1)[0]
        inv = np.tril(inv) + np.tril(inv, -1).T
        w = inv - np.outer(a, a)
        g = [0.5 * ti * np.vdot(w, m) for ti, m in zip(t, mats)]
        g += [0.5 * t[-2] * np.trace(w), 0.5 * t[-1] * (np.diag(w) * noise).sum()]
        return 0.5 * y @ a + np.log(np.diag(chol)).sum(), np.array(g)

    r = minimize(
        loss,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(low, high)),
        options=dict(maxiter=40, ftol=1e-6),
    )
    return {
        name: float(x) for name, x in zip(names + ["parish", "sampling"], np.exp(r.x))
    }


def _job(a) -> tuple:
    pair, k, n = a
    p = Parishes(transition(*pair))
    if k < K and p.national[k] < NEW:
        return pair, k, None  # the party did not stand
    chance = np.sqrt(p.cast0)
    i = np.sort(
        np.random.default_rng(0).choice(
            len(p), min(n, len(p)), replace=False, p=chance / chance.sum()
        )
    )
    return pair, k, fit(p, k, i, *history(p))


def moving_together(p: Parishes) -> np.ndarray:
    """Correlation between the outputs' surprises, from the averages of the municipalities."""
    s, w = p.surprise(), p.cast1
    mun = np.unique(p.t.municipality, return_inverse=True)[1]
    total = np.bincount(mun, w)
    a = np.column_stack([np.bincount(mun, w * s[:, k]) / total for k in range(K + 1)])
    a = a - (a * total[:, None]).sum(0) / total.sum()
    c = (a * total[:, None]).T @ a / total.sum()
    sd = np.sqrt(np.diag(c))
    sd[sd == 0] = 1
    c = c / np.outer(sd, sd)
    c[np.diag_indices(K + 1)] = 1
    return c


@lru_cache(maxsize=None)
def _saved() -> dict:
    with open(FILE, encoding="utf-8") as f:
        return json.load(f)


def _earlier(second: int) -> List[str]:
    return [f"{a}-{b}" for a, b in PAIRS if b < second]


def variances(second: int) -> Dict[str, Dict[str, float]]:
    """Variance of each link for each output, from the elections before `second`.

    The parties' own estimates are noisy and look alike, so all parties share one average (POOL);
    turnout keeps its own."""
    saved = _saved()["variances"]
    names = LINKS + ["parish", "sampling"]
    rows = {
        o: [saved[p][o] for p in _earlier(second) if saved[p].get(o)] for o in OUTPUTS
    }
    everyone = [r for o in OUTPUTS[:-1] for r in rows[o]]
    mean = lambda rs, n: (
        float(np.mean([r[n] for r in rs if n in r])) if any(n in r for r in rs) else 0.0
    )
    out = {}
    for o in OUTPUTS:
        base = everyone if o != "TURNOUT" else rows[o]
        out[o] = {}
        for n in names:
            own = [r[n] for r in rows[o] if n in r]
            out[o][n] = (sum(own) + POOL * mean(base, n)) / (len(own) + POOL)
    return out


def correlation(second: int) -> np.ndarray:
    c = np.mean([_saved()["together"][p] for p in _earlier(second)], axis=0)
    return 0.9 * c + 0.1 * np.eye(K + 1)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--sample", type=int, default=SAMPLE)
    a.add_argument("--jobs", type=int, default=4)
    a = a.parse_args()
    t = time.time()
    found = {f"{x}-{y}": {} for x, y in PAIRS}
    with ProcessPoolExecutor(a.jobs) as pool:
        for pair, k, r in pool.map(
            _job, [(p, k, a.sample) for p in PAIRS for k in range(K + 1)]
        ):
            found[f"{pair[0]}-{pair[1]}"][OUTPUTS[k]] = r and {
                n: float(f"{v:.4g}") for n, v in r.items()
            }
    together = {
        f"{x}-{y}": moving_together(Parishes(transition(x, y))).round(3).tolist()
        for x, y in PAIRS
    }
    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(
            {"sample": a.sample, "variances": found, "together": together}, f, indent=1
        )
    print(f"{FILE}: {len(PAIRS)} pairs, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
