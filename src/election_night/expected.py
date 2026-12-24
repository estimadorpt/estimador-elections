"""What each parish was expected to give, before the first count.

Two things are known: how the parish voted at the last legislative election, and what the polls say
of the country now. The swing rule joins them. Where a European or presidential election was held in
between, part of that vote's own local surprise is carried over too: Chega's map of 2022 was already
visible in the presidential election of 2021.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .parishes import (
    BETWEEN,
    BETWEEN_DATES,
    CATEGORIES,
    ELECTIONS,
    PARTIES,
    K,
    Transition,
    between,
    crosswalk,
)

RISING = 0.5  # a rising party gains half in proportion, half the same number of points everywhere
FALLING = 0.0  # a falling one loses in proportion to what it had
MEMORY_YEARS = 2.0  # an election held t years after the last legislative one carries t / (t + this)
NEW = 1e-3  # a national share below this: the party did not stand


def swing(
    national: np.ndarray, national0: np.ndarray, share0: np.ndarray
) -> np.ndarray:
    """Expected share of each category in each parish, given the national shares now and before."""
    absent = national0 < NEW
    ratio = np.where(absent, 1.0, share0 / np.clip(national0, 1e-6, None))
    proportional = national * ratio
    uniform = np.clip(share0 + (national - national0), 0, None)
    w = np.where(national < national0, FALLING, RISING)
    x = (1 - w) * proportional + w * uniform
    return x / x.sum(1, keepdims=True)


def slope(second: int, election: str, first: int) -> float:
    """How much of the in-between election's local surprise to expect again: more the longer after
    the last legislative election it was held."""
    years = (
        pd.Timestamp(BETWEEN_DATES[election]) - pd.Timestamp(ELECTIONS[first])
    ).days / 365.25
    return years / (years + MEMORY_YEARS)


def carried(t: Transition) -> tuple[np.ndarray, np.ndarray]:
    """(surprise of each parish at the latest in-between election, expected slope), by category.

    The surprise is on the square-root scale and zero for the average voter; the slope is zero where
    the party had no candidate of its own."""
    share0, national0 = (
        t.votes0 / t.votes0.sum(1, keepdims=True),
        t.votes0.sum(0) / t.votes0.sum(),
    )
    voters = t.votes0.sum(1) / t.votes0.sum()
    local, slopes = np.zeros((len(t), K)), np.zeros(K)
    for election in BETWEEN.get(t.second, []):  # in date order: the latest one wins
        d = between(election)
        ran = [c for c in d.columns if c in PARTIES]
        votes = d[ran].mul(d.votes, axis=0) if d[ran].max().max() <= 1 else d[ran]
        total = d.votes
        if t.second == 2015:
            unit = crosswalk()[1]
            votes, total = (
                votes.groupby(unit.reindex(votes.index)).sum(),
                total.groupby(unit.reindex(total.index)).sum(),
            )
        votes = votes.reindex(t.codes).fillna(0)
        total = total.reindex(t.codes).fillna(1).clip(lower=1)
        for party in ran:
            k = CATEGORIES.index(party)
            national = votes[party].sum() / total.sum()
            ratio = 1.0 if national0[k] < NEW else share0[:, k] / national0[k]
            m = RISING * national * ratio + (1 - RISING) * np.clip(
                share0[:, k] + national - national0[k], 0, None
            )
            s = np.sqrt(votes[party].values / total.values) - np.sqrt(
                np.clip(m, 1e-6, None)
            )
            local[:, k] = s - (voters * s).sum()
            slopes[k] = slope(t.second, election, t.first)
    return local, slopes
