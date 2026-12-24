"""National poll aggregation as a weekly random walk (the "rw" model).

Why this exists
---------------
`DynamicGPElectionModel` writes national opinion as three Hilbert-space GPs over the whole
calendar (2009 to the target election). With L = c * half-range ~ 5,500 days, its 40 basis
functions cannot draw anything with a period shorter than 4L/m ~ 550 days, so the "14-day" GP
moves on a ~1.5-year scale and the model cannot follow a campaign. Its pollster bias is one
static vector for 16 years, and its forecast has no term for the industry-wide polling error
of the election being forecast.

This model is the standard dynamic poll aggregator of the literature (Jackman 2005; Linzer
2013; Stoetzer et al. 2019), adapted to a multiparty system:

* opinion: per-party log-ratio random walk on a weekly grid, with party-specific volatility,
  started at each party's first appearance (Chega, IL, Livre did not exist in 2009); the
  softmax runs over the parties that exist at each date;
* polls: Dirichlet-multinomial around softmax(opinion + house effect of the pollster +
  industry bias of the election cycle);
* house effects: pollster x party, zero-sum across pollsters (relative to the average
  pollster) and across parties;
* industry bias: one zero-sum vector per election cycle, drawn around a persistent mean
  (``persistent_bias=True``) or around zero. For past cycles the election result pins it; for
  the cycle being forecast it is only weakly informed (by how the cycle's first polls compare
  with the previous result), so its prior spread enters the forecast. This is the term that
  makes intervals honest about polling misses like Chega 2025 or PS 2022;
* results: national results enter as a Dirichlet-multinomial with a high concentration, so
  the random walk passes (almost) through each result.

District shares and seats are not in this model: they are derived from the national draws by
`src.processing.district_swing` (swing from the last election, with calibrated noise), which
backtests better than static district offsets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

PARTIES_DEFAULT = ["PS", "CH", "IL", "BE", "CDU", "PAN", "L", "AD"]
MASK_LOG = -30.0  # log-weight given to a party that does not exist yet


@dataclass
class RWConfig:
    step_days: int = 7
    innovation_sd_prior: float = 0.04  # weekly sd of a party's log-ratio (HalfNormal scale)
    house_sd_prior: float = 0.10
    bias_sd_prior: float = 0.10  # spread of the cycle industry bias around its mean
    persistent_bias: bool = False  # learn a mean bias that carries into the next cycle
    persistent_bias_sd: float = 0.05
    poll_concentration_prior: tuple = (2.0, 0.01)  # Gamma(alpha, beta) for the DM concentration
    result_concentration: float = 20000.0  # national results: the walk passes through them
    entry_lead_days: int = 30  # a party "exists" this many days before its first non-zero share
    # A weekly left-right swing shared by every party of a bloc, on top of each party's own step
    # (HalfNormal scale of its weekly sd; 0 = independent parties). Blocs as in
    # src.processing.polling_error.LEFT_RIGHT. Off by default: on six elections at 56 days
    # (rw_nobias_bloc, 23 Nov 2026) the data put its weekly sd at about 0.006, against ~0.03 for
    # each party's own step, and it scored slightly worse on national, seat and right-bloc CRPS.
    bloc_swing_sd_prior: float = 0.0
    # Architecture options under test (Nov 2026), both off by default:
    # * pollster_concentration: each pollster gets its own Dirichlet-multinomial concentration
    #   (log-normal around the shared one, as the GP's `pollster_concentration`), so a noisy firm
    #   weighs less than its sample size says;
    # * house_drift_sd_prior: a pollster's house effect may move from one election cycle to the
    #   next (HalfNormal scale of the per-cycle deviation; 0 = one house effect for 17 years).
    #   The deviations sum to zero over parties and over the pollsters active in each cycle, so
    #   they never add an industry-wide bias.
    pollster_concentration: bool = False
    house_drift_sd_prior: float = 0.0
    # Momentum bias (24 Nov 2026 bias test, M2): polls misread a party in proportion to how far
    # its opinion has moved since the previous election, logit offset = beta x (eta now - eta at
    # the last result), centred over the parties that existed at both dates. beta < 0 means a
    # growing party is under-polled and a shrinking one over-polled, whichever party it is.
    # Normal(0, momentum_bias_sd) prior on beta; 0 = off.
    momentum_bias_sd: float = 0.0
    # The firms a party's leans are measured against (24 Dec 2026). "all": every firm's lean for the
    # party adds up to zero, those that never asked about it included. "measured": only the firms
    # that ever reported it. It matters where polls missed in one direction and part of the archive
    # is older than the party: three firms last seen before Chega existed can soak up the lean that
    # the others share. See docs/house_reference_2026-12-24.md. The backtests ran "all"; the live
    # estimate runs "measured" since 24 Dec 2026 (forecast_rw.HOUSE_REFERENCE).
    house_reference: str = "all"


@dataclass
class RWData:
    parties: List[str]
    grid: pd.DatetimeIndex  # weekly grid, ends exactly on the target date
    exists: np.ndarray  # (T, P) bool
    poll_t: np.ndarray
    poll_pollster: np.ndarray
    poll_cycle: np.ndarray
    poll_counts: np.ndarray
    pollsters: List[str]
    cycles: List[str]  # election dates (str) of each cycle; the last one is the target
    result_t: np.ndarray
    result_cycle: np.ndarray
    result_counts: np.ndarray
    target_t: int
    extra: Dict = field(default_factory=dict)
    poll_reported: Optional[np.ndarray] = None  # (N, P) bool; None = every existing party reported
    poll_prev_result_t: Optional[np.ndarray] = None  # (N,) grid index of the previous result; -1 if none


def _to_grid_index(dates: pd.Series | pd.DatetimeIndex, grid: pd.DatetimeIndex) -> np.ndarray:
    d = pd.to_datetime(pd.Series(dates)).values.astype("datetime64[D]").astype(np.int64)
    g = grid.values.astype("datetime64[D]").astype(np.int64)
    idx = np.searchsorted(g, d)
    idx = np.clip(idx, 0, len(g) - 1)
    prev = np.clip(idx - 1, 0, len(g) - 1)
    choose_prev = np.abs(d - g[prev]) <= np.abs(g[idx] - d)
    return np.where(choose_prev, prev, idx).astype(int)


def prepare_rw_data(
    polls: pd.DataFrame,
    results_national: pd.DataFrame,
    target_date: str | pd.Timestamp,
    historical_dates: Sequence[str],
    parties: Sequence[str] = PARTIES_DEFAULT,
    cfg: RWConfig = RWConfig(),
) -> RWData:
    """Build the arrays the model needs.

    polls: one row per poll with columns date, pollster, and integer counts per party
        (as `ElectionDataset.polls_train`).
    results_national: one row per past election with election_date and counts per party.
    historical_dates: past election dates (any order); only those before target_date are used.
    """
    parties = list(parties)
    target = pd.Timestamp(target_date).normalize()
    past = sorted(pd.Timestamp(d) for d in historical_dates if pd.Timestamp(d) < target)
    polls = polls[pd.to_datetime(polls["date"]) <= target].copy()
    start = min(pd.to_datetime(polls["date"]).min(), past[0] if past else target)
    n_steps = int(np.ceil((target - start).days / cfg.step_days)) + 1
    grid = pd.DatetimeIndex([target - pd.Timedelta(days=cfg.step_days * k) for k in range(n_steps)][::-1])

    cycles_end = past + [target]
    cycle_names = [d.strftime("%Y-%m-%d") for d in cycles_end]

    def cycle_of(dates):
        d = pd.to_datetime(pd.Series(dates)).values
        ends = np.array(cycles_end, dtype="datetime64[ns]")
        # a poll belongs to the first election on or after it (strictly after for exit polls,
        # which ElectionDataset already drops)
        return np.searchsorted(ends, d, side="left").clip(0, len(ends) - 1)

    res = results_national.reset_index(drop=True).copy()
    res["election_date"] = pd.to_datetime(res["election_date"])
    res = res[res["election_date"].isin(past)].sort_values("election_date")

    # party existence: first date with a non-zero share in any poll or result
    first_seen = {}
    for p in parties:
        dates = []
        nz = polls.loc[polls[p] > 0, "date"]
        if len(nz):
            dates.append(pd.to_datetime(nz).min())
        nzr = res.loc[res[p] > 0, "election_date"]
        if len(nzr):
            dates.append(nzr.min())
        first_seen[p] = min(dates) - pd.Timedelta(days=cfg.entry_lead_days) if dates else target + pd.Timedelta(days=1)
    exists = np.stack([(grid >= first_seen[p]) for p in parties], axis=1)

    pollster_codes, pollsters = pd.factorize(polls["pollster"], sort=True)
    poll_t = _to_grid_index(polls["date"], grid)
    # a poll must not use a party that the grid says does not exist yet
    poll_counts = polls[parties].to_numpy().astype(int)
    poll_counts = np.where(exists[poll_t], poll_counts, 0)
    # A party with no count in a poll was not reported separately (PAN in 249 polls of
    # 2011-2018, Livre in 196 of 2015-2022 sit in "others"): it is left out of that poll's
    # likelihood instead of being read as zero support.
    poll_reported = poll_counts > 0

    result_counts = res[parties].to_numpy().astype(np.int64)
    result_t = _to_grid_index(res["election_date"], grid)
    result_counts = np.where(exists[result_t], result_counts, 0)

    # the grid week of the result that opened each poll's cycle (-1 before the first result)
    poll_cycle = cycle_of(polls["date"]).astype(int)
    result_t_by_date = dict(zip(res["election_date"], result_t))
    opening = np.array(
        [result_t_by_date.get(cycles_end[c - 1], -1) if c >= 1 else -1 for c in range(len(cycles_end))], dtype=int
    )
    poll_prev_result_t = opening[poll_cycle]

    return RWData(
        parties=parties,
        grid=grid,
        exists=exists,
        poll_t=poll_t,
        poll_pollster=pollster_codes.astype(int),
        poll_cycle=poll_cycle,
        poll_counts=poll_counts,
        pollsters=list(pollsters),
        cycles=cycle_names,
        result_t=result_t,
        result_cycle=np.arange(len(res)),
        result_counts=result_counts,
        target_t=len(grid) - 1,
        extra={"first_seen": first_seen},
        poll_reported=poll_reported,
        poll_prev_result_t=poll_prev_result_t,
    )


def momentum_weights(data: RWData) -> np.ndarray:
    """(N, P) 1.0 where a poll's party existed both at the poll and at the previous result."""
    prev = data.poll_prev_result_t
    if prev is None:
        return np.zeros_like(data.poll_counts, dtype=float)
    has = prev >= 0
    both = data.exists[data.poll_t] & data.exists[np.where(has, prev, 0)] & has[:, None]
    return both.astype(float)


def measured_by(data: RWData) -> np.ndarray:
    """(J, P) bool: the firms that ever reported each party."""
    reported = data.poll_reported if data.poll_reported is not None else data.exists[data.poll_t]
    out = np.zeros((len(data.pollsters), len(data.parties)), bool)
    np.logical_or.at(out, data.poll_pollster, reported)
    return out


def lean_basis(counted: np.ndarray) -> np.ndarray:
    """(J*P, K) orthonormal basis of the leans whose sum is zero over the parties for each firm, and
    over the `counted` firms for each party. K independent standard normals on it are the leans'
    prior; with every firm counted that is the zero-sum normal over both axes."""
    J, P = counted.shape
    cells = np.arange(J * P).reshape(J, P)
    rules = np.zeros((J + P, J * P))
    for j in range(J):
        rules[j, cells[j]] = 1.0
    for p in range(P):
        rules[J + p, cells[counted[:, p], p]] = 1.0
    _, size, rows = np.linalg.svd(rules)
    return rows[int((size > 1e-9).sum()) :].T


def build_rw_model(data: RWData, cfg: RWConfig = RWConfig()) -> pm.Model:
    T, P = data.exists.shape
    J = len(data.pollsters)
    C = len(data.cycles)
    coords = {
        "time": data.grid.strftime("%Y-%m-%d"),
        "parties": data.parties,
        "pollsters": data.pollsters,
        "cycles": data.cycles,
        "polls": np.arange(len(data.poll_t)),
        "results": np.arange(len(data.result_t)),
    }
    # innovations only count once a party exists (before that its level is irrelevant)
    step_mask = data.exists.astype(float).copy()
    step_mask[0] = 0.0
    log_mask = np.where(data.exists, 0.0, MASK_LOG)
    with pm.Model(coords=coords) as model:
        level0 = pm.ZeroSumNormal("level0", sigma=1.5, dims="parties")
        sigma_rw = pm.HalfNormal("sigma_rw", sigma=cfg.innovation_sd_prior, dims="parties")
        z = pm.Normal("z_rw", 0.0, 1.0, dims=("time", "parties"))
        steps = z * sigma_rw[None, :] * step_mask * np.sqrt(cfg.step_days / 7.0)
        if cfg.bloc_swing_sd_prior > 0:
            from src.processing.polling_error import bloc_signs

            sigma_bloc = pm.HalfNormal("sigma_bloc", sigma=cfg.bloc_swing_sd_prior)
            f = pm.Normal("z_bloc", 0.0, 1.0, dims="time")
            signs = bloc_signs(data.parties)[None, :]
            steps = steps + f[:, None] * sigma_bloc * signs * step_mask * np.sqrt(cfg.step_days / 7.0)
        eta = pm.Deterministic("eta", level0[None, :] + pt.cumsum(steps, axis=0), dims=("time", "parties"))
        log_mask_t = pt.as_tensor_variable(log_mask)

        # house effects: zero-sum over pollsters and over parties
        sigma_house = pm.HalfNormal("sigma_house", sigma=cfg.house_sd_prior, dims="parties")
        if cfg.house_reference == "all":
            house_raw = pm.ZeroSumNormal("house_raw", sigma=1.0, dims=("pollsters", "parties"), n_zerosum_axes=2)
        elif cfg.house_reference == "measured":
            basis = lean_basis(measured_by(data))
            free = pm.Normal("house_free", 0.0, 1.0, shape=basis.shape[1])
            house_raw = pt.dot(basis, free).reshape((J, P))
        else:
            raise ValueError(f"unknown house_reference {cfg.house_reference!r}")
        house = pm.Deterministic("house", house_raw * sigma_house[None, :], dims=("pollsters", "parties"))
        house_polls = house[data.poll_pollster]
        if cfg.house_drift_sd_prior > 0:
            active = np.zeros((C, J))
            active[data.poll_cycle, data.poll_pollster] = 1.0
            n_active = np.maximum(active.sum(1, keepdims=True), 1.0)
            sigma_drift = pm.HalfNormal("sigma_house_drift", sigma=cfg.house_drift_sd_prior)
            drift_raw = pm.Normal("house_drift_raw", 0.0, 1.0, dims=("cycles", "pollsters", "parties"))
            d = drift_raw - drift_raw.mean(axis=2, keepdims=True)
            d = d - (d * active[:, :, None]).sum(axis=1, keepdims=True) / n_active[:, :, None]
            drift = pm.Deterministic("house_drift", sigma_drift * d * active[:, :, None], dims=("cycles", "pollsters", "parties"))
            house_polls = house_polls + drift[data.poll_cycle, data.poll_pollster]

        # industry bias per cycle
        sigma_bias = pm.HalfNormal("sigma_bias", sigma=cfg.bias_sd_prior)
        bias_raw = pm.ZeroSumNormal("bias_raw", sigma=1.0, dims=("cycles", "parties"))
        if cfg.persistent_bias:
            bias_mean = pm.ZeroSumNormal("bias_mean", sigma=cfg.persistent_bias_sd, dims="parties")
            bias = pm.Deterministic("bias", bias_mean[None, :] + sigma_bias * bias_raw, dims=("cycles", "parties"))
        else:
            bias = pm.Deterministic("bias", sigma_bias * bias_raw, dims=("cycles", "parties"))

        if data.poll_reported is not None:
            poll_mask = np.where(data.poll_reported, 0.0, MASK_LOG)
        else:
            poll_mask = log_mask[data.poll_t]
        logits_polls = eta[data.poll_t] + house_polls + bias[data.poll_cycle] + poll_mask
        if cfg.momentum_bias_sd > 0:
            w = momentum_weights(data)
            prev = np.where(data.poll_prev_result_t >= 0, data.poll_prev_result_t, 0)
            move = eta[data.poll_t] - eta[prev]
            n_w = np.maximum(w.sum(1, keepdims=True), 1.0)
            centred = (move - (move * w).sum(axis=1, keepdims=True) / n_w) * w
            beta = pm.Normal("momentum_beta", 0.0, cfg.momentum_bias_sd)
            logits_polls = logits_polls + beta * centred
        p_polls = pt.special.softmax(logits_polls, axis=1)
        conc = pm.Gamma("concentration_polls", alpha=cfg.poll_concentration_prior[0], beta=cfg.poll_concentration_prior[1])
        conc_polls = conc
        if cfg.pollster_concentration:
            sigma_pc = pm.HalfNormal("sigma_pollster_concentration", sigma=0.5)
            pc_raw = pm.Normal("pollster_concentration_raw", 0.0, 1.0, dims="pollsters")
            conc_j = pm.Deterministic("pollster_concentration", conc * pt.exp(sigma_pc * pc_raw), dims="pollsters")
            conc_polls = conc_j[data.poll_pollster][:, None]
        n_polls = data.poll_counts.sum(1)
        pm.DirichletMultinomial(
            "poll_obs", n=n_polls, a=conc_polls * p_polls + 1e-10, observed=data.poll_counts, dims=("polls", "parties")
        )

        if len(data.result_t):
            logits_res = eta[data.result_t] + log_mask_t[data.result_t]
            p_res = pt.special.softmax(logits_res, axis=1)
            pm.DirichletMultinomial(
                "result_obs",
                n=data.result_counts.sum(1),
                a=cfg.result_concentration * p_res + 1e-10,
                observed=data.result_counts,
                dims=("results", "parties"),
            )

        pm.Deterministic(
            "share_target",
            pt.special.softmax(eta[data.target_t] + log_mask_t[data.target_t], axis=0),
            dims="parties",
        )
    return model


def national_share_draws(idata, data: RWData, t_index: Optional[int] = None) -> np.ndarray:
    """(S, P) draws of national shares at grid point t_index (default: the target)."""
    if t_index is None or t_index == data.target_t:
        x = idata.posterior["share_target"].stack(s=("chain", "draw")).transpose("s", "parties").values
        return np.asarray(x)
    eta = idata.posterior["eta"].isel(time=t_index).stack(s=("chain", "draw")).transpose("s", "parties").values
    logits = eta + np.where(data.exists[t_index], 0.0, MASK_LOG)[None, :]
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)
