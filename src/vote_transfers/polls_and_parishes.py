"""One transfer table from the surveys and from every parish's two results, for two past elections.

Written by Gemini for a blind contest in December 2026 and kept as it was tested (docs/vote_transfers.md):
a change of anything below needs new tests on true counts. It has three steps.

1. **The parishes.** Each group of earlier voters splits among the later parties by a multinomial logit
   whose terms are the município, the district and the parish's census traits; the parish's later result is
   Dirichlet-multinomial around the sum. The table is the sum over parishes, each one settled to its own two
   results. Leaving out a fifth of the municípios at a time gives the errors.
2. **How far to believe them.** The surveys alone give another table. How much the two differ on the pairs of
   parties that the surveys covered, once a common difference in loyalty is set aside, is the error given to
   the parishes' table. Parishes that share their voters' moves with census traits make this large by themselves.
3. **Both together.** Sampling (NUTS) of the national table, both totals exact, given the surveys, the parishes'
   table with that error, and the bounds that each parish's results set on every cell. A survey carries its
   house's lean and its own, people who moved and name today's party as last time's, and earlier abstainers who
   say that they voted.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import split_gelman_rubin
from numpyro.infer import MCMC, NUTS, init_to_median
from scipy.optimize import minimize, minimize_scalar

from .model import Survey  # it also turns on jax's double precision
from .night import fit_totals

SMALL = 0.002  # added to a share before its logarithm: below it, cells hardly count
TRAITS, TRAITS_BY_GROUP = 25, 16  # main components of the census traits: for all voters, and for each group apart
FOLDS = 5
PARISHES_SEED, SAMPLER_SEED = 0, 42
# The surveys say more about each cell than the parishes do, whose cells move together.
PARISHES_WEIGHT = 0.5
LEAST_ERROR = 0.16
CHAINS, WARMUP, DRAWS = 4, 600, 600
WORST_RHAT = 1.05


class Parishes(NamedTuple):
    """What the parishes say: a table (shares of the roll) and the error of each cell's logarithm."""

    table: np.ndarray
    error: np.ndarray


def _centred(x, axis: int = -1):
    return x - x.mean(axis, keepdims=True)


def _settle(links, log_rows, log_cols, steps: int):
    """Log-shares with these links, on these totals."""

    def step(links, _):
        links = links - jax.scipy.special.logsumexp(links, axis=1, keepdims=True) + log_rows[:, None]
        return links - jax.scipy.special.logsumexp(links, axis=0, keepdims=True) + log_cols[None, :], None

    return jax.lax.scan(step, links, None, length=steps)[0]


def _search(loss, start: np.ndarray, steps: int) -> np.ndarray:
    """Where L-BFGS stops. The step limits are part of the method: they are what the tests ran."""
    slope = jax.jit(jax.value_and_grad(loss))

    def both(x):
        value, gradient = slope(x)
        return float(value), np.array(gradient, dtype=float)

    return minimize(both, start, jac=True, method="L-BFGS-B", options={"maxiter": steps}).x


def components(traits: np.ndarray) -> np.ndarray:
    """The traits' main components, each with a standard deviation of one."""
    z = np.asarray(traits, float)
    z = z[:, z.std(0) > 1e-8]
    z = (z - z.mean(0)) / z.std(0)
    keep = min(TRAITS, z.shape[1], len(z) - 1)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    z = u[:, :keep] * s[:keep]
    return z / np.maximum(z.std(0), 1e-8)


def from_parishes(
    earlier: np.ndarray,
    later: np.ndarray,
    town: np.ndarray,
    traits: Optional[np.ndarray] = None,
    district: Optional[np.ndarray] = None,
) -> Parishes:
    """Step 1. `earlier` and `later` are parishes x K people; `town` and `district` number each one's own."""
    n, k = earlier.shape
    towns = int(town.max()) + 1
    districts = 0 if district is None or district.max() == 0 else int(district.max()) + 1
    z = np.zeros((n, 0)) if traits is None else components(traits)
    wide, by_group = z.shape[1], min(TRAITS_BY_GROUP, z.shape[1])
    people = earlier.sum(1)
    # Where the municípios are few, each gets links of its own and not only leanings.
    own = towns * k * k <= 5000 and towns >= 2
    own_sd = min(0.6, 0.18 * np.sqrt(n / (towns * k))) if own else 0.0
    parts = [("links", (k, k)), ("town", (towns, k))]
    parts += [("district", (districts, k))] if districts else []
    parts += [("own", (towns, k, k))] if own else []
    parts += [("traits", (wide, k)), ("traits_by_group", (by_group, k, k))] if wide else []
    size = sum(int(np.prod(shape)) for _, shape in parts) + 1  # the last is how alike parishes are

    def split(x) -> dict:
        out, at = {}, 0
        for name, shape in parts:
            step = int(np.prod(shape))
            out[name] = _centred(x[at : at + step].reshape(shape))
            at += step
        return out

    def moves(x, town, district, z):
        """In each parish, how each group of earlier voters splits."""
        p = split(x)
        lean = p["town"][town]
        if districts:
            lean = lean + p["district"][district]
        eta = p["links"][None] + lean[:, None, :]
        if own:
            eta = eta + p["own"][town]
        if wide:
            eta = eta + (z @ p["traits"])[:, None, :]
            eta = eta + jnp.einsum("pq,qrc->prc", z[:, :by_group], p["traits_by_group"])
        return jax.nn.softmax(eta, axis=2)

    where = jnp.array(town), jnp.array(np.zeros(n, int) if district is None else district), jnp.array(z)

    def fit(use: np.ndarray, start: np.ndarray, steps: int) -> np.ndarray:
        b, a, roll = (jnp.array(m[use]) for m in (earlier, later, people))
        mix = b / roll[:, None]
        here = tuple(w[use] for w in where)
        total = jnp.array(later[use].sum(0) / later[use].sum())

        def loss(x):
            p, split_of = split(x), moves(x, *here)
            penalty = 0.5 * jnp.sum(((p["links"] - 2.0 * jnp.eye(k)) / 2.0) ** 2) + 0.5 * jnp.sum(
                (p["town"] / 0.7) ** 2
            )
            if districts:
                penalty = penalty + 0.5 * jnp.sum((p["district"] / 0.6) ** 2)
            if own:
                penalty = penalty + 0.5 * jnp.sum((p["own"] / own_sd) ** 2)
            if wide:
                penalty = penalty + 0.5 * jnp.sum((p["traits"] / (0.8 / jnp.sqrt(wide))) ** 2)
                penalty = penalty + 0.5 * jnp.sum((p["traits_by_group"] / (0.45 / jnp.sqrt(by_group))) ** 2)
            country = jnp.einsum("pk,pkj->j", b, split_of) / b.sum()
            penalty = penalty + 0.5 * jnp.sum(((country - total) / 1e-3) ** 2)
            alpha = jnp.maximum(jnp.exp(jnp.clip(x[-1], 1.0, 9.0)) * jnp.einsum("pk,pkj->pj", mix, split_of), 1e-8)
            whole, log_gamma = alpha.sum(1), jax.scipy.special.gammaln
            fits = log_gamma(whole) - log_gamma(roll + whole) + (log_gamma(a + alpha) - log_gamma(alpha)).sum(1)
            return penalty - fits.sum()

        return _search(loss, start, steps)

    def table(x) -> np.ndarray:
        out = fit_totals(np.array(moves(jnp.array(x), *where)), earlier, later, steps=20).sum(0)
        return out / out.sum()

    start = np.zeros(size)
    start[: k * k] = (2.0 * np.eye(k)).ravel()
    start[-1] = np.log(400.0)
    best = fit(np.ones(n, bool), start, 250)

    rng = np.random.default_rng(PARISHES_SEED)
    block, blocks = (town, towns) if towns >= 2 else (np.arange(n), n)
    order, folds, logs = rng.permutation(blocks), min(FOLDS, blocks), []
    for f in range(folds):
        use = ~np.isin(block, order[f::folds])
        if use.sum() >= max(k, 5):
            logs.append(np.log(table(fit(use, best, 70)) + SMALL))
    if len(logs) < 2:
        return Parishes(table(best), np.full((k, k), 0.15))
    spread = np.array(logs) - np.mean(logs, axis=0)
    error = np.sqrt((len(logs) - 1) / len(logs) * (spread**2).sum(0))
    return Parishes(table(best), np.maximum(error, 0.03))


def _reported(table, forget, claim, today, rows):
    """What people say. `forget` of those who moved between parties name today's as last time's. `claim` of the
    earlier abstainers who vote now say that they voted: `today` of them for today's party, the others for any,
    by its size (`rows`)."""
    k = table.shape[0]
    voted = table[: k - 1, : k - 1]
    moved = forget * voted * (1.0 - jnp.eye(k - 1))
    said = table.at[: k - 1, : k - 1].set(voted - moved + jnp.diag(moved.sum(0)))
    claimed = claim * table[k - 1, : k - 1]
    said = said.at[k - 1, : k - 1].add(-claimed)
    share = rows[: k - 1] / rows[: k - 1].sum()
    return said.at[: k - 1, : k - 1].add(jnp.diag(today * claimed) + (1.0 - today) * jnp.outer(share, claimed))


def _surveys_fit(said, leans, seen) -> float:
    """How well the reported table, with each survey's leans, gives the surveys' counts."""
    fit = 0.0
    for lean, (groups, answers, counts) in zip(leans, seen):
        e = jnp.maximum(groups @ (said * jnp.exp(lean[0, :, None] + lean[1, None, :])) @ answers.T, 1e-12)
        fit = fit + jnp.sum(counts * jnp.log(e / e.sum()))
    return fit


def parishes_error(parishes: np.ndarray, surveys: Sequence[Survey], rows: np.ndarray, cols: np.ndarray) -> float:
    """Step 2: how far the parishes' table is from the surveys' own, on the logarithm."""
    k, n = len(rows), len(surveys)
    house, houses, seen = _seen(surveys)
    log_rows, log_cols, cells = jnp.log(rows), jnp.log(cols), k * k

    def links(x):
        x = x[:cells].reshape(k, k)
        return x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + x.mean()

    def loss(x):
        of_links, (u, v, w), rest = links(x), x[cells : cells + 3], x[cells + 3 :]
        of_house = _centred(rest[: 2 * houses * k].reshape(houses, 2, k))
        of_survey = _centred(rest[2 * houses * k :].reshape(n, 2, k))
        said = _reported(jnp.exp(_settle(of_links, log_rows, log_cols, 35)), *map(jax.nn.sigmoid, (u, v, w)), rows)
        penalty = ((u + 0.85) / 0.55) ** 2 + ((v + 1.5) / 1.8) ** 2 + ((w - 1.2) / 0.8) ** 2
        penalty = penalty + jnp.sum(((of_links - 2.5 * jnp.eye(k)) / 1.5) ** 2)
        penalty = penalty + jnp.sum(of_house**2) / 0.16**2 + jnp.sum(of_survey**2) / 0.12**2
        return 0.5 * penalty - _surveys_fit(said, of_house[house] + of_survey, seen)

    start = np.zeros(cells + 3 + 2 * (houses + n) * k)
    start[:cells] = (2.5 * np.eye(k)).ravel()
    start[cells : cells + 3] = [-0.85, -1.5, 1.2]
    surveys_table = _settle(links(jnp.array(_search(loss, start, 300))), log_rows, log_cols, 150)

    big = (rows[:, None] > 0.005) & (cols[None, :] > 0.005)
    covered = big & (_covered(surveys, k) >= 15)
    covered = covered if covered.sum() >= k else big
    weight = np.sqrt(np.exp(np.array(surveys_table)) + SMALL)[covered]

    def apart(loyalty: float) -> float:
        moved = _settle(surveys_table + loyalty * jnp.eye(k), log_rows, log_cols, 30)
        gap = (np.log(parishes + SMALL) - np.log(np.exp(np.array(moved)) + SMALL))[covered]
        return float((weight * gap**2).sum() / weight.sum())

    return float(np.sqrt(minimize_scalar(apart, bounds=(-1.5, 1.5), method="bounded").fun))


def _seen(surveys: Sequence[Survey]) -> Tuple[np.ndarray, int, List[tuple]]:
    """Each survey's house as a number, how many houses, and what each survey saw."""
    houses = sorted({s.house for s in surveys})
    seen = [tuple(jnp.array(np.asarray(m, float)) for m in (s.groups, s.answers, s.counts)) for s in surveys]
    return np.array([houses.index(s.house) for s in surveys]), len(houses), seen


def _covered(surveys: Sequence[Survey], k: int) -> np.ndarray:
    """Interviews behind each cell, where a survey asked about that one group and that one party."""
    out = np.zeros((k, k))
    for s in surveys:
        rows, cols = (np.flatnonzero(m.sum(1) == 1) for m in (s.groups, s.answers))
        at = np.ix_(s.groups[rows].argmax(1), s.answers[cols].argmax(1))
        np.add.at(out, at, s.counts[np.ix_(rows, cols)])
    return out


def bounds(earlier: np.ndarray, later: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The least and the most that each cell can be, given every parish's two results (Duncan and Davis 1953)."""
    b, a, roll = earlier[:, :, None], later[:, None, :], earlier.sum(1)[:, None, None]
    return np.maximum(0.0, b + a - roll).sum(0) / roll.sum(), np.minimum(b, a).sum(0) / roll.sum()


def _together(rows, cols, surveys, parishes: Parishes, error: float, least, most):
    """Step 3, as numpyro runs it. The sites keep the names they had in the tests: the draws depend on them."""
    k, n = len(rows), len(surveys)
    house, houses, seen = _seen(surveys)
    log_rows, log_cols, eye = jnp.log(rows), jnp.log(cols), jnp.eye(k)
    counted = (rows[:, None] > 0.003) & (cols[None, :] > 0.003)
    weight = PARISHES_WEIGHT * (k - 1.0) ** 2 / counted.sum()
    witness, spread = jnp.log(parishes.table + SMALL)[counted], jnp.array(parishes.error)[counted]
    positive = dist.TruncatedNormal(0.9, 0.6, low=0.15, high=3.5)
    normal = dist.Normal(0.0, 1.0)

    def model():
        stay, stay_sd = numpyro.sample("mu_d", dist.Normal(3.0, 1.5)), numpyro.sample("tau_d", positive)
        of_party = numpyro.sample("d_raw", normal.expand([k]))
        move_sd = numpyro.sample("tau_off", positive)
        of_pair = numpyro.sample("L_off_raw", normal.expand([k, k]))
        links = jnp.diag(stay + stay_sd * of_party) + move_sd * of_pair * (1.0 - eye)
        links = links - links.mean(1, keepdims=True) - links.mean(0, keepdims=True) + links.mean()
        log_table = _settle(links, log_rows, log_cols, 28)
        table = numpyro.deterministic("T", jnp.exp(log_table))
        outside = jax.nn.relu(least - table) ** 2 + jax.nn.relu(table - most) ** 2
        numpyro.factor("dd_bounds", -0.5 * outside.sum() / 2e-3**2)

        forget = numpyro.sample("lc", dist.Beta(4.5, 10.5))
        claim, today = numpyro.sample("lnv", dist.Beta(0.6, 1.8)), numpyro.sample("qt", dist.Beta(5.0, 2.0))
        lean_sd = numpyro.sample("sig_tot", dist.TruncatedNormal(0.20, 0.05, low=0.10, high=0.35))
        shared = numpyro.sample("rho_f", dist.Beta(2.0, 2.0))
        of_house = _centred(numpyro.sample("ab_f_raw", normal.expand([houses, 2, k])))
        of_survey = _centred(numpyro.sample("ab_p_raw", normal.expand([n, 2, k])))
        lean = jnp.sqrt(shared) * of_house[house] + jnp.sqrt(1.0 - shared) * of_survey
        lean = lean_sd * jnp.sqrt(k / (k - 1.0)) * lean
        numpyro.factor("poll_ll", _surveys_fit(_reported(table, forget, claim, today, rows), lean, seen))

        loyalty = numpyro.sample("delta_hom", dist.Normal(0.25, 0.45))  # places make voters look loyal
        off = error * numpyro.sample("eta_eco", dist.LogNormal(0.0, 0.25))
        read = _settle(log_table + loyalty * eye, log_rows, log_cols, 18)
        fits = dist.StudentT(4.0, jnp.log(jnp.exp(read) + SMALL)[counted], jnp.sqrt(spread**2 + off**2))
        numpyro.factor("eco_ll", weight * fits.log_prob(witness).sum())

    return model


def agreed(chains: np.ndarray) -> np.ndarray:
    """The chains' tables (chains x draws x K x K) in one list, if the chains tell the same story."""
    worst = float(np.max(split_gelman_rubin(np.log(chains))))
    if not worst < WORST_RHAT:
        raise RuntimeError(f"the chains disagree (R-hat {worst:.3f})")
    return chains.reshape(-1, *chains.shape[2:])


def fit(
    surveys: Sequence[Survey],
    earlier: np.ndarray,
    later: np.ndarray,
    town: np.ndarray,
    traits: Optional[np.ndarray] = None,
    district: Optional[np.ndarray] = None,
    warmup: int = WARMUP,
    draws: int = DRAWS,
) -> Tuple[np.ndarray, np.ndarray]:
    """The table, and its draws (n x K x K): shares of the roll, on the parishes' totals. Raises if the chains
    disagree."""
    if not surveys:
        raise ValueError("no surveys")
    rows, cols = (m.sum(0) / m.sum() for m in (earlier, later))
    parishes = from_parishes(earlier, later, town, traits, district)
    error = max(parishes_error(parishes.table, surveys, rows, cols), LEAST_ERROR)
    model = _together(rows, cols, surveys, parishes, error, *bounds(earlier, later))
    sampler = MCMC(
        NUTS(model, target_accept_prob=0.90, max_tree_depth=9, init_strategy=init_to_median(num_samples=20)),
        num_warmup=warmup,
        num_samples=draws,
        num_chains=CHAINS,
        chain_method="parallel" if jax.local_device_count() >= CHAINS else "vectorized",
        progress_bar=False,
    )
    sampler.run(jax.random.PRNGKey(SAMPLER_SEED))
    tables = agreed(np.array(sampler.get_samples(group_by_chain=True)["T"], dtype=float))
    return fit_totals(np.median(tables, axis=0), rows, cols), tables
