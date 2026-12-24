"""The vote in each municipality (src/election_night/municipalities.py)."""

import numpy as np
import pytest

from src.election_night import municipalities as m
from src.election_night.municipality_files import addresses
from src.election_night.parishes import (
    CATEGORIES,
    PARTIES,
    UPCOMING,
    K,
    between,
    transition,
    upcoming,
)

SOUTH = ("02", "07", "12")  # Beja, Évora, Portalegre: small enough for a quick test


@pytest.fixture(scope="module")
def places():
    t = transition(2024, 2025)
    t = t.take(np.isin(t.district, SOUTH))
    return m.Municipalities(t, t.votes0.sum(0) / t.votes0.sum())


def test_what_places_do_beyond_the_rule_adds_up_to_nothing(places):
    w = places.voters / places.voters.sum()
    for root in places.roots:
        assert np.abs(w @ root).max() < 1e-6


def test_every_draw_is_a_whole_result(places):
    national = np.repeat(places.p.national0[None], 50, 0)
    x = places.draws(national)
    assert x.shape == (50, len(places.codes), K)
    assert np.allclose(x.sum(-1), 1) and x.min() >= 0


def test_a_better_national_result_is_a_better_result_everywhere(places):
    ps = CATEGORIES.index("PS")
    more = places.p.national0.copy()
    more[ps] += 0.05
    more /= more.sum()
    a, b = (places.draws(np.repeat(n[None], 20, 0)) for n in (places.p.national0, more))
    assert (b[:, :, ps].mean(0) > a[:, :, ps].mean(0)).all()


def test_the_next_election_starts_from_the_last_and_reads_nothing_after_it():
    t = upcoming()
    assert (t.first, t.second) == (2025, UPCOMING)
    t = t.take(np.isin(t.district, SOUTH))
    hidden = t.take(np.ones(len(t), bool))
    hidden.votes1 = np.ones_like(t.votes1)
    national = t.votes0.sum(0) / t.votes0.sum()
    a, b = (m.Municipalities(x, national).draws(national[None]) for x in (t, hidden))
    assert np.allclose(a, b)


def test_of_a_presidential_election_only_the_party_whose_leader_ran_counts():
    assert between("presidenciais_2021").columns.tolist() == ["CH", "votes"]
    now = between("presidenciais_2026")
    assert len(now) == 3092 and now.columns.tolist() == ["CH", "votes"]
    assert now.CH.sum() / now.votes.sum() == pytest.approx(0.228, abs=0.002)


def test_jpp_is_named_where_it_is_strong():
    other = m.other_lists(2025)
    assert other["name"]["3108"] == "JPP"
    assert other.share["3108"] == pytest.approx(0.246, abs=0.001)
    assert (other.share[other.index.str[:2] < "30"] < m.SHOWN_OTHER).all()


def test_blank_and_null_votes_and_other_lists_keep_their_part():
    before = np.r_[np.full(8, 0.95 / 8), 0.03, 0.02]
    x = m.with_the_rest(np.full((5, 8), 0.125), before)
    assert np.allclose(x.sum(1), 1)
    assert (x[:, 8:] > 0).all()


def test_the_2025_replay_calls_most_places_and_its_margins_hold():
    row, _ = m._past((2025, 400, 1.0))
    assert row["right"] > 0.72 > row["same as last"]
    assert 0.85 < row["in90"] < 0.99


def test_the_file_names_every_place_and_its_chances_add_up():
    r = np.random.default_rng(0)
    polled = np.array([25.5, 29.4, 28.4, 6.3, 4.1, 3.0, 2.1, 1.4])
    draws = polled * np.exp(0.14 * r.normal(size=(200, 8)))
    out = m.estimate(draws, PARTIES)
    assert len(out["places"]) == 308
    assert sum(f["likeliest"] for f in out["firsts"].values()) == 308
    for place in out["places"].values():
        assert sum(place["first"].values()) == pytest.approx(1, abs=0.005)
        assert all(
            a <= b <= c for a, b, c in zip(place["low"], place["share"], place["high"])
        )


def test_two_places_with_one_name_get_two_addresses():
    got = addresses({"0806": "Lagoa", "4201": "Lagoa", "0101": "Águeda"})
    assert got == {"0806": "lagoa", "4201": "lagoa-acores", "0101": "agueda"}
