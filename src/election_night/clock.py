"""The night of 6 October 2019 by the clock: the one count whose timing can be recovered.

`data/election_night/arrivals_2019.csv` (scripts/rebuild_count_2019.py) holds the time at which each
parish came in, worked out from a record of the district totals every five minutes. A few parishes
were withdrawn and put back later; those rows have `in` = -1.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List

import numpy as np
import pandas as pd

from .parishes import INPUTS

NIGHT = 2019


def minute(time: str) -> int:
    """Minutes since midnight of election day: "00:35" is the night after, 1475."""
    hour, minutes = int(time[:2]), int(time[3:5])
    return 60 * (hour + 24 * (hour < 12)) + minutes


@lru_cache(maxsize=None)
def arrivals() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(INPUTS, "arrivals_2019.csv"), dtype={"code": str})
    return d.assign(minute=d.time.map(minute))


def times() -> List[str]:
    """Every time at which the count changed, in order."""
    return sorted(arrivals().time.unique(), key=minute)


def counted_by(codes, time: str) -> np.ndarray:
    """Mask over `codes` (parishes) of those counted at that time."""
    d = arrivals()
    now = d[d.minute <= minute(time)].groupby("code")["in"].sum()
    return now.reindex(codes).fillna(0).values > 0


def sequence(codes) -> np.ndarray:
    """Parish numbers in the order in which they first came in."""
    first = arrivals().query("`in` > 0").groupby("code").minute.min()
    return np.argsort(first.reindex(codes).values, kind="stable")
