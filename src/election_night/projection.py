"""The projection: what is counted, plus what the surprises so far say about what is not.

    night = Night(transition(2024, 2025), national=polls)
    state = night.update(counted)            # counted: which parishes are published
    votes = night.draws(state)               # simulations x constituencies x categories
    summary = summarise(votes, seats_by_district, other_share)

Every output (ten categories and turnout) is one Gaussian process over the parishes; its covariance
is the sum of the links of covariance.py. A counted parish fixes its own surprise up to the luck of
few voters, and the process carries it to the rest. The polls, and an exit poll if there is one, come
in at the end as measurements of the national total, so they fade by themselves as the count grows.

The links are wider than the average of past elections by one factor, `SPREAD`, set on the replays so
that the margins hold as often as they say. Reading that factor from the night itself was tried and
made the margins worse: the small parishes that come first are calm, and say nothing about the cities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sl

from .covariance import OUTPUTS, Parishes, history, links, logit, shared_links
from .expected import FALLING, NEW, RISING
from .learn import correlation, variances
from .parishes import CATEGORIES, PARTIES, K, Transition

POLL_ERROR = 0.15  # sd of the polls' national share, relative to p(1 - p)
POLL_ERROR_SMALL = 0.004  # and at least this much, for the small parties
UNPOLLED_ERROR = (
    0.7  # the same for a party the polls did not measure, relative to its share
)
OTHER_ERROR = 0.35  # and for other lists, and blank and null votes
NATIONAL_SD = (
    0.08  # prior sd of a surprise shared by the whole country, on the square-root scale
)
TURNOUT_SD = 0.25  # the same for turnout, on the logit scale
CARRY_SD = 0.25  # how unsure we are of the slope on the in-between election
SHAPE_SD = 0.5  # and of how much of a party's rise or fall is the same number of points everywhere
SPREAD = 2.2  # variance of the links against the average of past elections
# A parish further than this from what was expected of it, in standard deviations, is taken for a typing
# error. Of the 15,409 parish results of the five nights replayed four go past it (one of them a boycott);
# AD's votes entered under another list do in 97% of parishes, a digit too many in 99%.
STRANGE = 4.0


@dataclass
class State:
    """What is known after a set of parishes is counted."""

    counted: np.ndarray  # parish numbers
    out: np.ndarray  # parish numbers still to come
    mean: (
        np.ndarray
    )  # (parishes out, outputs): expected square-root shares and logit turnout
    voters_out: np.ndarray  # expected voters in each parish still to come
    district_mean: (
        np.ndarray
    )  # (districts, outputs): share of what is out; its voters in the last column
    district_root: (
        list  # one square root of the covariance between districts per output
    )
    district_count: np.ndarray  # (districts, categories): votes counted


class Night:
    """One election night. `national` holds the polls' shares of the eight parties (any scale); `absent`
    are the parties with no list of their own on the ballot: they get no votes."""

    def __init__(
        self,
        t: Transition,
        national: Dict[str, float],
        spread: float = SPREAD,
        absent: Sequence[str] = (),
    ):
        self.t, self.spread = t, spread
        self.absent = np.isin(CATEGORIES, list(absent))
        self.national, self.national_sd = self._polls(t, national)
        self.p = p = Parishes(t, self.national)
        self.district_names, self.district_no = np.unique(
            t.district, return_inverse=True
        )
        self.in_district = np.eye(len(self.district_names))[self.district_no]
        self.prior = np.column_stack(
            [np.clip(np.sqrt(p.expected) + p.shift, 0.005, None), logit(p.turnout0)]
        )
        self.variances, self.together = variances(t.second), correlation(t.second)
        self.links, self.free = self._links()

    # --- before the count ---

    @staticmethod
    def _polls(
        t: Transition, national: Dict[str, float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Expected shares of all votes cast, and how far the polls may be from them."""
        before = t.votes0.sum(0) / t.votes0.sum()
        polled = np.array([national.get(x, 0.0) for x in PARTIES], float)
        polled = 100 * polled / polled.sum()
        missing = polled < 0.05
        polled[missing & (before[: len(PARTIES)] < NEW)] = 0.0
        polled[missing & (before[: len(PARTIES)] >= NEW)] = 1.0
        n = np.r_[polled / polled.sum() * (1 - before[8:].sum()), before[8:]]
        sd = np.hypot(POLL_ERROR * n * (1 - n), POLL_ERROR_SMALL)
        sd[8:] = OTHER_ERROR * n[8:]
        sd[:8][missing] = np.hypot(UNPOLLED_ERROR * n[:8][missing], POLL_ERROR_SMALL)
        return n, sd

    def _links(self):
        """The sum of the links for each output, and three directions apart from them: a surprise of the
        whole country, an error in the slope on the in-between election, and an error in the shape of
        the swing (`lean`: the same points everywhere against in proportion)."""
        p, i = self.p, np.arange(len(self.p))
        shared, (past, latest) = shared_links(p, i), history(p)
        w = p.voters / p.voters.sum()
        sums, free = [], []
        for k, name in enumerate(OUTPUTS):
            v = self.variances[name]
            total = np.zeros((len(p), len(p)))
            for link, m in links(p, k, i, shared, past, latest).items():
                total += self.spread * v[link] * m
            sums.append(total)
            if k == K:
                free.append(np.full((len(p), 1), TURNOUT_SD))
                continue
            # one more point for the country, spread over parishes as the swing rule spreads it
            rising = RISING if self.national[k] >= p.national0[k] else FALLING
            ratio = (
                p.share0[:, k] / p.national0[k]
                if p.national0[k] > NEW
                else np.ones(len(p))
            )
            shape = ((1 - rising) * ratio + rising) / (
                2 * np.sqrt(np.clip(p.expected[:, k], 2e-3, None))
            )
            shape /= (w * shape).sum()
            uniform = np.clip(
                p.share0[:, k] + self.national[k] - p.national0[k], 0, None
            )
            lean = (uniform - self.national[k] * ratio) / (
                2 * np.sqrt(np.clip(p.expected[:, k], 2e-3, None))
            )
            root = np.sqrt(p.expected[:, k]) + 1e-6
            lean -= (w * lean * root).sum() / (
                w * root
            ).sum()  # it must not move the national total
            free.append(
                np.column_stack(
                    [NATIONAL_SD * shape, CARRY_SD * p.carried[:, k], SHAPE_SD * lean]
                )
            )
        return sums, free

    # --- during the count ---

    def _noise(self, k: int, i: np.ndarray) -> np.ndarray:
        v = self.variances[OUTPUTS[k]]
        return v["sampling"] * self.p.noise(k, i) + self.spread * v["parish"]

    def _observed(self, i: np.ndarray) -> np.ndarray:
        cast = self.t.votes1[i].sum(1)
        return np.column_stack(
            [
                np.sqrt(self.t.votes1[i] / cast[:, None]),
                logit(cast / self.t.registered1[i]),
            ]
        )

    def publish(
        self, which: np.ndarray, votes: np.ndarray, roll: np.ndarray, cds: np.ndarray
    ) -> None:
        """On a real night: the results of these parishes as they now stand (`cds` is the part of AD's
        votes that a CDS list of its own had). A parish corrected later is published again.
        """
        t = self.t
        t.votes1[which], t.registered1[which], t.cds1[which] = votes, roll, cds
        self.p.cast1[which] = votes.sum(1)

    def strange(self, which: np.ndarray) -> np.ndarray:
        """How far each of these parishes is from what was expected of it before the night, in standard
        deviations, on the output where it is furthest. Past `STRANGE` it is more likely a typing error.
        """
        off = np.abs(self._observed(which) - self.prior[which])
        far = np.zeros(len(which))
        for k in range(K + 1):
            var = np.diag(self.links[k])[which] + (self.free[k][which] ** 2).sum(1)
            far = np.maximum(
                far, off[:, k] / np.sqrt(var + self._noise(k, np.asarray(which)))
            )
        return far

    def update(self, counted: np.ndarray) -> State:
        """Take in the parishes published so far (a mask over the parishes)."""
        o, u = np.flatnonzero(counted), np.flatnonzero(~np.asarray(counted, bool))
        t, d = self.t, self.in_district
        y = self._observed(o) - self.prior[o] if len(o) else np.zeros((0, K + 1))
        mean, roots = np.zeros((len(u), K + 1)), [None] * (K + 1)
        at_district = np.zeros((d.shape[1], K + 1))
        roll, voters, share = t.registered1[u], None, None
        for k in [K] + list(range(K)):  # turnout first: it weighs the rest
            f, link = self.free[k], self.links[k]
            m = self.prior[u, k].copy()
            if len(o):
                a = link[np.ix_(o, o)] + f[o] @ f[o].T
                a[np.diag_indices(len(o))] += self._noise(k, o)
                chol = sl.cholesky(a, lower=True, check_finite=False, overwrite_a=True)
                cross = link[np.ix_(o, u)] + f[o] @ f[u].T
                m += cross.T @ sl.cho_solve((chol, True), y[:, k], check_finite=False)
            mean[:, k] = m
            if k == K:
                turnout = 1 / (1 + np.exp(-m))
                voters = roll * turnout
                share = np.clip(d[u].T @ voters, 1e-9, None)
                w = d[u] * (voters * (1 - turnout))[:, None]
                at_district[:, K] = d[u].T @ voters
            else:
                m = np.clip(m, 0, None)
                w = d[u] * (2 * voters * m)[:, None] / share
            c = w.T @ (link[np.ix_(u, u)] @ w) + (f[u].T @ w).T @ (f[u].T @ w)
            if len(o):
                b = sl.solve_triangular(chol, cross @ w, lower=True, check_finite=False)
                c -= b.T @ b
            if (
                k < K
            ):  # the mean of a square: add the variance of the parish's own surprise
                own = np.diag(link)[u] + (f[u] ** 2).sum(1)
                if len(o):
                    few = np.random.default_rng(1).choice(
                        len(u), min(80, len(u)), replace=False
                    )
                    b = sl.solve_triangular(
                        chol, cross[:, few], lower=True, check_finite=False
                    )
                    own = (
                        np.full(len(u), max((own[few] - (b**2).sum(0)).mean(), 0.0))
                        if len(u)
                        else own
                    )
                at_district[:, k] = d[u].T @ (voters * (m**2 + own)) / share
            e, q = np.linalg.eigh((c + c.T) / 2)
            roots[k] = (q * np.sqrt(np.clip(e, 0, None))) @ q.T
        count = d[o].T @ t.votes1[o] if len(o) else np.zeros((d.shape[1], K))
        return State(o, u, mean, voters, at_district, roots, count)

    def draws(
        self,
        s: State,
        polls: bool = True,
        exit_poll: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        n: int = 4000,
        seed: int = 0,
    ) -> np.ndarray:
        """Simulated final votes: (n, districts, categories). `exit_poll` is (shares, sds) by category,
        missing where it gives none."""
        nd = s.district_mean.shape[0]
        size = nd * (K + 1)
        mean = s.district_mean.T.ravel()
        cov = np.zeros((size, size))
        for a in range(K + 1):
            for b in range(K + 1):
                block = self.together[a, b] * (
                    s.district_root[a] @ s.district_root[b].T
                )
                cov[a * nd : (a + 1) * nd, b * nd : (b + 1) * nd] = block
        voters = s.district_mean[:, K]
        total = s.district_count.sum() + voters.sum()
        measured = [(self.national, self.national_sd)] if polls else []
        measured += [exit_poll] if exit_poll is not None else []
        rows, value, sd = [], [], []
        for share, error in measured:
            for k in np.flatnonzero(
                np.isfinite(share) & np.isfinite(error) & (np.nan_to_num(error) > 0)
            ):
                h = np.zeros(size)
                h[k * nd : (k + 1) * nd] = voters / total
                rows.append(h)
                value.append(share[k] - s.district_count[:, k].sum() / total)
                sd.append(error[k])
        if rows and voters.sum() > 0:
            h, value = np.array(rows), np.array(value)
            gain = np.linalg.solve(h @ cov @ h.T + np.diag(np.square(sd)), h @ cov).T
            mean = mean + gain @ (value - h @ mean)
            cov = cov - gain @ h @ cov
        e, q = np.linalg.eigh((cov + cov.T) / 2)
        z = np.random.default_rng(seed).normal(size=(n, size))
        x = (mean + z @ (q * np.sqrt(np.clip(e, 0, None))).T).reshape(n, K + 1, nd)
        share = np.clip(x[:, :K].transpose(0, 2, 1), 0, None)
        share[:, :, self.absent] = 0
        whole = share.sum(-1, keepdims=True)
        share = share / np.where(whole > 0, whole, 1)
        return s.district_count[None] + share * np.clip(x[:, K], 0, None)[:, :, None]


# --- seats and summaries -----------------------------------------------------------------------


def dhondt(votes: np.ndarray, seats: int) -> np.ndarray:
    """Seats by D'Hondt for many counts at once: votes (n, lists) -> seats (n, lists)."""
    n, lists = votes.shape
    quotients = (votes[:, :, None] / np.arange(1, seats + 1, dtype=float)).reshape(
        n, lists * seats
    )
    top = np.argpartition(-quotients, seats - 1, axis=1)[:, :seats] // seats
    out = np.zeros((n, lists), int)
    np.add.at(out, (np.repeat(np.arange(n), seats), top.ravel()), 1)
    return out


def seats(
    votes: np.ndarray,
    districts: Sequence[str],
    seat_map: Dict[str, int],
    other: Dict[str, float],
    cds: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Seats (n, districts, 9 lists). The last list is the largest of the others: it stands with the
    share `other` of their votes it had last time in that constituency (JPP in Madeira). `cds` is the
    part of AD's votes that went to a CDS list of its own, where there was one: AD's seats are then
    those of the two lists together.
    """
    out = np.zeros((votes.shape[0], len(districts), 9), int)
    for j, d in enumerate(districts):
        apart = (cds or {}).get(d, 0.0)
        v = np.column_stack([votes[:, j, :9], apart * votes[:, j, 0]])
        v[:, 0] *= 1 - apart
        v[:, 8] *= other.get(d, 0.0)
        z = dhondt(v, seat_map[d])
        out[:, j] = z[:, :9]
        out[:, j, 0] += z[:, 9]
    return out


def with_abstention(votes: np.ndarray, roll: float) -> np.ndarray:
    """National votes by draw, those who did not vote in the last column: (n, 11), each row the roll."""
    v = votes.sum(1)
    return np.column_stack([v, np.clip(roll - v.sum(1), 0, None)])


def national_shares(votes: np.ndarray) -> np.ndarray:
    v = votes.sum(1)
    return v / v.sum(1, keepdims=True)
