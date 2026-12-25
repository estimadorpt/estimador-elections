"""The vote in each municipality (src/election_night/municipalities.py and municipality_files.py)."""

import json

import numpy as np
import pytest

from src.election_night import municipalities as m
from src.election_night.municipality_files import (
    addresses,
    came_first,
    list_share,
    names,
)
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


def test_a_list_at_home_keeps_its_share_whatever_the_small_lists_do_elsewhere():
    t = transition(2024, 2025)
    t = t.take(np.isin(t.district, ["30"]))
    now = t.votes0.sum(0) / t.votes0.sum()
    places = m.Municipalities(t, now)
    at = places.codes.tolist().index("3108")  # Santa Cruz
    before, oth = m.other_lists(2024).share["3108"], CATEGORIES.index("OTH")
    for others in (
        0.3,
        3,
    ):  # a third of the small lists' vote across the country, or three times it
        national = now.copy()
        national[oth] *= others
        x = places.draws(np.repeat(national[None] / national.sum(), 400, 0))
        assert np.allclose(x.sum(-1), 1) and x.min() >= 0
        jpp = x[:, at, oth] * m.other_lists(2024).part["3108"]
        assert jpp.mean() == pytest.approx(before, abs=0.005)
        assert jpp.std() == pytest.approx(np.hypot(*m.HOME_LIST_SD), rel=0.15)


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


def test_two_lists_with_the_same_votes_both_came_first():
    winner = came_first(2009)
    assert winner["4202"] == "AD=PS"  # Nordeste, 1,099 votes each
    assert came_first(2011)["1206"] == "AD=PS"  # Crato, 699 each
    assert winner[""] == "PS"
    parishes = came_first(2025, 6)
    assert (parishes.str.contains("=")).sum() == 10
    assert parishes.map(lambda f: len(set(f.split("="))) == f.count("=") + 1).all()


def test_a_list_of_one_region_has_its_own_share_at_each_election():
    assert list_share(2011, "JPP").max() == 0  # it had not been founded
    assert list_share(2025, "JPP")["3108"] == pytest.approx(0.246, abs=0.001)
    assert list_share(2025, "JPP", 6)["310804"] == pytest.approx(0.386, abs=0.001)
    assert list_share(2025, "JPP", 0)[""] == pytest.approx(0.0034, abs=0.0005)


def test_names_are_written_out(tmp_path):
    folder = tmp_path / "public/data/population/v1.0.0"
    folder.mkdir(parents=True)
    places = {
        "municipalities": [["0210", "Moura", "02"]],
        "parishes": [
            [
                "021001",
                "União das freguesias de Moura (Santo Agostinho) e Santo Amador",
            ],
            ["141602", "União de freguesias da cidade de Santarém"],
            ["180601", "Fragosela"],
        ],
    }
    (folder / "places.json").write_text(json.dumps(places), encoding="utf-8")
    got = names(str(tmp_path))
    assert got["021001"] == "Moura (Santo Agostinho) e Santo Amador"
    assert got["141602"] == "Cidade de Santarém"
    assert (got["180601"], got["0210"]) == ("Fragosela", "Moura")
