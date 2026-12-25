"""The two sentences the live estimate prints by rule: what moved, and how far a majority is."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.live_sentences import band, clear, winners
from src.models.poll_rw_fast import (
    Variances,
    likely_path,
    national_shares,
    possible_shares,
)
from src.models.poll_rw_model import RWConfig, prepare_rw_data

SOME = ["PS", "CH", "AD"]
KNOWN = Variances(step=np.full(3, 0.03), house=np.full(3, 0.1), concentration=500.0)


def _week(*means, half=2.0):
    mean = np.array(means, float)
    return mean, mean - half, mean + half


def test_a_change_is_named_when_it_leaves_the_margin_of_both_weeks():
    # Each week is known to 2 points either way, so their difference to 2.8 (the site's own test has the same case).
    said = clear(_week(22.7, 22.9, 17.1), _week(20.0, 20.0, 20.0))
    assert np.isnan(said[0])
    assert said[1:] == pytest.approx([2.9, -2.9])


def test_a_sure_change_of_less_than_a_point_is_not_named():
    assert np.isnan(clear(_week(1.8, half=0.1), _week(1.0, half=0.1))[0])


def test_only_the_near_side_of_each_margin_counts():
    # Rising, what counts is how low now and how high then can be, however far the other sides go.
    now, then = (24.0, 23.0, 30.0), (22.0, 10.0, 23.0)
    as_bands = [tuple(np.array([v]) for v in week) for week in (now, then)]
    assert clear(*as_bands) == pytest.approx([2.0])
    assert clear(*as_bands[::-1]) == pytest.approx([-2.0])
    now = (24.0, 20.0, 24.5)
    assert np.isnan(clear(tuple(np.array([v]) for v in now), as_bands[1])[0])


def _data():
    polls = [
        {
            "date": f"2026-05-{day:02d}",
            "pollster": firm,
            "PS": 400,
            "CH": 300,
            "AD": 300,
        }
        for day in (4, 11, 18, 25)
        for firm in "ABC"
    ]
    result = {
        "election_date": "2025-05-18",
        "PS": 300_000,
        "CH": 300_000,
        "AD": 400_000,
    }
    return prepare_rw_data(
        pd.DataFrame(polls),
        pd.DataFrame([result]),
        "2026-06-01",
        ["2025-05-18"],
        SOME,
        RWConfig(),
    )


def test_possible_paths_lie_around_the_likeliest_one():
    data = _data()
    path = likely_path(data, KNOWN)
    assert path[-1] == pytest.approx(national_shares(data, KNOWN))
    assert path.sum(1) == pytest.approx(np.ones(len(path)))
    last, election = len(path) - 1, data.result_t[0]
    draws = possible_shares(
        data, KNOWN, [last, last - 26, election], 4000, np.random.default_rng(0)
    )
    assert draws.shape == (4000, 3, 3)
    assert draws.mean(0) == pytest.approx(path[[last, last - 26, election]], abs=0.004)
    # The election's own week is known, half a year later with no polls is not.
    _, low, high = band(draws)
    assert (high - low)[2].max() < 0.02 < (high - low)[1].min()


def test_a_party_that_does_not_exist_yet_has_no_share():
    data = _data()
    data.exists[:-4, 1] = False
    draws = possible_shares(data, KNOWN, [-1, 0], 50, np.random.default_rng(0))
    assert (draws[:, 1, 1] == 0).all() and (draws[:, 0, 1] > 0).all()


def test_every_winner_is_tried_on_the_map_of_every_other_election():
    table = winners()
    years = sorted(set(table.election))
    assert (
        len(table) == len(years) * (len(years) - 1)
        and (table["map"] != table.election).all()
    )
    # What the site says of this count, on its method page and in docs/live_sentences_2026-12-25.md.
    off = (table.said - table.won).abs()
    assert off.mean() < 1.5 and off.max() <= 4
