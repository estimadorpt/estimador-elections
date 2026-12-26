"""Official results of 2019 to 2025 by parish, over the ten categories of a transfer table."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import ABSTAINED, CATEGORIES, OTHER

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data")
PSD_CDS = ["PPD/PSD", "CDS-PP", "PPM", "CDS-PP.PPM", "PPD/PSD.CDS-PP", "PPD/PSD.CDS-PP.PPM"]
LISTS = {
    "AD": PSD_CDS,  # PSD and CDS add up, whether or not they ran together
    "PS": ["PS"],
    "CH": ["CH"],
    "IL": ["IL"],
    "L": ["L", "L/TDA"],
    "CDU": ["PCP-PEV"],
    "BE": ["B.E."],
    "PAN": ["PAN"],
}
LAST_MAINLAND_DISTRICT = 18
MIN_PEOPLE = 50


def parish_results(year: int, mainland: bool = False) -> pd.DataFrame:
    """People by parish (rows, by code) and category; blank and null votes count as OTHER."""
    d = pd.read_parquet(os.path.join(DATA, f"legislativas_{year}.parquet"))
    d = d.rename(columns={"territoryCode": "territory_code"})
    code = d["territory_code"].str.replace("LOCAL-", "", regex=False)
    out = pd.DataFrame({p: d[[c for c in names if c in d]].fillna(0).sum(axis=1) for p, names in LISTS.items()})
    out[OTHER] = d["number_voters"] - out.sum(axis=1)
    out[ABSTAINED] = d["subscribed_voters"] - d["number_voters"]
    out.index = code
    if mainland:
        out = out[code.str[:2].astype(int).to_numpy() <= LAST_MAINLAND_DISTRICT]
    if (out < 0).any(axis=None):
        raise ValueError(f"{year}: a parish counts more votes than voters")
    return out[list(CATEGORIES)].astype(float)


def national_result(year: int) -> dict:
    """Shares of the people who voted, over the nine categories other than not voting."""
    votes = parish_results(year).drop(columns=ABSTAINED).sum()
    return (votes / votes.sum()).to_dict()


def parish_pair(first: int, second: int):
    """Both elections in the mainland parishes that exist in both, the second on the first's roll:
    (codes, earlier, later). The last bit added keeps an empty cell from locking the fit."""
    a, b = parish_results(first, True), parish_results(second, True)
    codes = a.index.intersection(b.index)
    a, b = a.loc[codes].to_numpy(), b.loc[codes].to_numpy()
    keep = (a.sum(1) > MIN_PEOPLE) & (b.sum(1) > MIN_PEOPLE)
    a, b = a[keep] + 0.3, b[keep] + 0.3
    return np.asarray(codes)[keep], a, b * (a.sum(1) / b.sum(1))[:, None]


def least_changed(first: int, second: int) -> float:
    """Of 100 people on the mainland's roll, the fewest who can have done something else at the second election:
    what each parish's totals cannot explain without a change, added up. No survey and no model. People who died, came
    of age or moved house between the two count as changes too."""
    _, earlier, later = parish_pair(first, second)
    return float(100 * np.abs(earlier - later).sum() / 2 / earlier.sum())
