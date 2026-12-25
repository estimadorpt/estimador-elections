"""The votes of 2009 and 2011 count in every district, also those of the parishes merged in 2013."""

import os

import pandas as pd
import pytest

from src.config import DATA_DIR
from src.data.multi_level_loaders import load_multi_level_results

FAMILIES = ["PS", "AD", "BE", "CDU", "PAN"]


@pytest.mark.parametrize("day", ["2009-09-27", "2011-06-05", "2015-10-04"])
@pytest.mark.parametrize("level", ["district", "municipality"])
def test_every_vote_has_a_place(day, level):
    placed = load_multi_level_results([day], FAMILIES, aggregate_to=level)
    raw = pd.read_parquet(os.path.join(DATA_DIR, f"legislativas_{day[:4]}.parquet"))
    assert len(placed) == {"district": 20, "municipality": 308}[level]
    assert placed["PS"].sum() == raw["PS"].sum()
    assert placed["number_voters"].sum() == raw["number_voters"].sum()


def test_the_country_votes_the_same_whatever_the_level():
    by_level = {
        level: load_multi_level_results(["2011-06-05"], FAMILIES, aggregate_to=level)[
            FAMILIES
        ].sum()
        for level in ("district", "municipality", "national")
    }
    assert by_level["district"].tolist() == by_level["national"].tolist()
    assert by_level["municipality"].tolist() == by_level["national"].tolist()
