"""What the European and presidential elections held since the last legislative one say of each district.

The swing rule moves every district from the last legislative election as the country moves. An
election held in between has already shown where a party does better or worse than that rule says.
Part of that gap is expected again: t / (t + 2) of it when it was held t years after the legislative
one, the share the parish model carries (`src/election_night/expected.py`). From a presidential
election only the vote of a party's own leader counts.

Tested under the protocol for district factors: docs/DISTRICT_FACTOR_PROTOCOL.md, "Elections held in
between".
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from src.election_night.expected import MEMORY_YEARS, NEW
from src.election_night.parishes import (
    BETWEEN_DATES,
    DISTRICTS,
    PARTIES,
    between,
    district_of,
)

SMALLEST = 1e-6  # a share is never taken as less than this


def held(after: pd.Timestamp, before: pd.Timestamp) -> List[str]:
    """The European and presidential elections between two dates, the oldest first."""
    dates = {e: pd.Timestamp(d) for e, d in BETWEEN_DATES.items()}
    return sorted(
        (e for e, d in dates.items() if after < d < before), key=dates.__getitem__
    )


@lru_cache(maxsize=None)
def votes_by_district(election: str) -> pd.DataFrame:
    """Votes of each party that stood, by district name, with all the votes cast in `votes`."""
    d = between(election)
    return d.groupby(d.index.map(district_of)).sum().rename(index=DISTRICTS)


def surprise(
    votes: pd.DataFrame, national: pd.Series, district: pd.DataFrame
) -> pd.DataFrame:
    """How much better each party did in each district than its national vote led to expect.

    national, district: shares at the last legislative election. The gap is on the square-root scale
    and zero for the average voter; it is zero everywhere for a party that did not stand.
    """
    cast = votes["votes"].reindex(district.index)
    out = pd.DataFrame(0.0, index=district.index, columns=district.columns)
    for party in votes.columns.intersection(PARTIES).intersection(district.columns):
        got = votes[party].reindex(district.index)
        now = got.sum() / cast.sum()
        before, last = district[party], national[party]
        ratio = 1.0 if last < NEW else before / last
        expected = (now * ratio + (before + now - last).clip(lower=0)) / 2
        gap = np.sqrt(got / cast) - np.sqrt(expected.clip(lower=SMALLEST))
        out[party] = gap - (cast * gap).sum() / cast.sum()
    return out


def carried(
    elections: Sequence[str],
    last: pd.Timestamp,
    national: pd.Series,
    district: pd.DataFrame,
    memory: float = MEMORY_YEARS,
) -> pd.DataFrame:
    """The part of those gaps to expect at the next legislative election, by district and party.

    last: the date of the last legislative election, whose shares are `national` and `district`.
    Where a party stood in more than one of `elections` (oldest first), the latest counts.
    """
    out = pd.DataFrame(0.0, index=district.index, columns=district.columns)
    for election in elections:
        votes = votes_by_district(election)
        years = (pd.Timestamp(BETWEEN_DATES[election]) - last).days / 365.25
        stood = votes.columns.intersection(out.columns)
        gap = surprise(votes, national, district)[stood]
        out[stood] = gap * years / (years + memory)
    return out


def carried_before(
    national: Dict[pd.Timestamp, pd.Series], district: Dict[pd.Timestamp, pd.DataFrame]
) -> Dict[pd.Timestamp, np.ndarray]:
    """`carried` for each past legislative election that had one held before it."""
    out = {}
    dates = sorted(national)
    for last, target in zip(dates, dates[1:]):
        elections = held(last, target)
        if elections:
            gap = carried(elections, last, national[last], district[last])
            out[target] = gap.to_numpy()
    return out
