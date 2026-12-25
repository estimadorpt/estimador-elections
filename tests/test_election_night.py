"""The election night projection (src/election_night)."""

import numpy as np
import pytest

from src.election_night import clock, replay
from src.election_night.covariance import Parishes
from src.election_night.expected import swing
from src.election_night.export_web import leads
from src.election_night.learn import correlation, variances
from src.election_night.parishes import (
    CATEGORIES,
    K,
    crosswalk,
    largest_other,
    results,
    transition,
)
from src.election_night.projection import Night, dhondt, national_shares, seats

SOUTH = ("02", "07", "12")  # Beja, Évora, Portalegre: small enough for a quick test


@pytest.fixture(scope="module")
def south():
    t = transition(2024, 2025)
    return t.take(np.isin(t.district, SOUTH))


@pytest.fixture(scope="module")
def night(south):
    return Night(south, replay.polls_before(2025))


# --- the parishes ---


def test_shares_are_of_all_votes_cast_and_reproduce_the_official_2025_result():
    v = results(2025)[CATEGORIES].sum()
    share = 100 * v / v.sum()
    assert share["AD"] == pytest.approx(32.7, abs=0.1)
    assert share["PS"] == pytest.approx(23.4, abs=0.1)
    assert share["CH"] == pytest.approx(22.6, abs=0.1)


def test_the_merger_of_2013_loses_no_votes_and_leaves_no_odd_unit():
    old, new = crosswalk()
    assert set(old) == set(new)
    t = transition(2011, 2015)
    kept = t.votes0.sum() / results(2011)[CATEGORIES].values.sum()
    assert kept > 0.999
    ratio = t.registered0 / t.registered1
    assert np.mean((ratio > 0.8) & (ratio < 1.3)) > 0.98


def test_jpp_is_most_of_the_other_votes_in_madeira():
    assert 0.6 < largest_other(2025)["30"] < 1


# --- what was expected ---


def test_swing_takes_from_a_falling_party_in_proportion_and_gives_half_of_a_rise_evenly():
    before = np.array([[0.6, 0.4], [0.2, 0.8]])
    national0 = np.array([0.4, 0.6])
    x = swing(np.array([0.5, 0.5]), national0, before)
    assert np.allclose(x.sum(1), 1)
    rising = 0.5 * before[:, 0] * 0.5 / 0.4 + 0.5 * (before[:, 0] + 0.1)
    falling = before[:, 1] * 0.5 / 0.6
    assert np.allclose(x[:, 0], rising / (rising + falling))


def test_a_new_party_is_expected_at_the_same_share_everywhere():
    before = np.array([[0.6, 0.4, 0.0], [0.2, 0.8, 0.0]])
    x = swing(np.array([0.36, 0.54, 0.1]), np.array([0.4, 0.6, 0.0]), before)
    assert x[0, 2] == pytest.approx(x[1, 2], rel=0.02)


def test_the_surprise_is_zero_where_the_result_is_the_expected_one(south):
    p = Parishes(south)
    south_as_expected = south.take(np.ones(len(south), bool))
    votes = np.clip(np.sqrt(p.expected) + p.shift, 0, None) ** 2
    south_as_expected.votes1 = votes / votes.sum(1, keepdims=True) * p.cast1[:, None]
    q = Parishes(south_as_expected, p.national)
    assert np.abs(q.surprise()[:, :K]).max() < 0.02


# --- the links ---


def test_links_use_only_earlier_elections():
    assert variances(2015) != variances(2025)
    for second in (2015, 2019, 2022, 2024, 2025):
        v = variances(second)
        assert all(np.isfinite(list(x.values())).all() for x in v.values())
        c = correlation(second)
        assert np.allclose(c, c.T) and np.linalg.eigvalsh(c).min() > 0


# --- the projection ---


def test_with_everything_counted_the_projection_is_the_count(night):
    v = night.draws(night.update(np.ones(len(night.t), bool)), n=5)
    assert np.allclose(v, (night.in_district.T @ night.t.votes1)[None])


def test_it_never_reads_a_parish_that_is_not_counted(south):
    polls = replay.polls_before(2025)
    counted = np.zeros(len(south), bool)
    counted[::7] = True
    hidden = south.take(np.ones(len(south), bool))
    hidden.votes1 = np.where(counted[:, None], south.votes1, 1.0)
    a, b = (Night(t, polls) for t in (south, hidden))
    a, b = a.draws(a.update(counted), n=50), b.draws(b.update(counted), n=50)
    assert np.allclose(a, b)


def test_a_surprise_in_the_counted_parishes_moves_the_rest_the_same_way(south):
    polls = replay.polls_before(2025)
    counted = np.zeros(len(south), bool)
    counted[::5] = True
    lucky = south.take(np.ones(len(south), bool))
    ch = CATEGORIES.index("CH")
    lucky.votes1 = south.votes1.copy()
    lucky.votes1[counted, ch] *= 1.3
    mean = []
    for t in (south, lucky):
        n = Night(t, polls)
        s = n.update(counted)
        mean.append(s.mean[:, ch].mean())
    assert mean[1] > mean[0] + 0.01


def test_margins_shrink_as_the_count_grows(night):
    sequence = replay.order(night, "size", 0)
    width = []
    for f in (0.05, 0.3, 0.8):
        s = national_shares(
            night.draws(night.update(replay.counted_at(night, sequence, f)), n=500)
        )
        width.append(s[:, 0].std())
    assert width[0] > width[1] > width[2]


def test_an_exit_poll_pulls_the_estimate_and_fades_with_the_count(night):
    share, sd = np.full(K, np.nan), np.full(K, np.nan)
    share[0], sd[0] = 0.5, 0.01
    sequence = replay.order(night, "size", 0)
    moved = []
    for f in (0.0, 0.9):
        s = night.update(replay.counted_at(night, sequence, f))
        plain, pulled = (
            national_shares(night.draws(s, n=400, exit_poll=e))[:, 0].mean()
            for e in (None, (share, sd))
        )
        moved.append(pulled - plain)
    assert moved[0] > 0.03
    assert abs(moved[1]) < 0.01


# --- seats ---


def test_dhondt_on_a_known_count():
    v = np.array([[100000.0, 80000.0, 30000.0], [30000.0, 80000.0, 100000.0]])
    assert dhondt(v, 7).tolist() == [[3, 3, 1], [1, 3, 3]]


def test_the_2025_count_gives_the_official_domestic_seats():
    t = transition(2024, 2025)
    names, number = np.unique(t.district, return_inverse=True)
    votes = np.zeros((1, len(names), K))
    np.add.at(votes[0], number, t.votes1)
    z = seats(votes, names, replay.seats_by_district(2025), largest_other(2025))[0].sum(
        0
    )
    official = dict(AD=89, PS=58, CH=58, IL=9, L=6, CDU=3, BE=1, PAN=1, OTH=1, BN=0)
    assert z.sum() == 226
    got = dict(zip(CATEGORIES, z.tolist()))
    assert {k: got.get(k, 0) for k in official} == official


@pytest.mark.parametrize(
    "year, ps, ad, first_count",
    [(2019, 106, 82, 0.061), (2022, 117, 76, None)],
)
def test_psd_and_cds_win_seats_as_the_two_lists_they_were(year, ps, ad, first_count):
    n = replay.night(year)
    votes, z = replay.result(year)
    assert z.sum() == 226
    assert (z[1], z[0]) == (ps, ad)
    # one list with the votes of both would have won more
    together = seats(
        (n.in_district.T @ n.t.votes1)[None],
        n.district_names,
        replay.seats_by_district(year),
        largest_other(year),
    )
    assert together[0, :, 0].sum() > ad
    # and the part of CDS is read from the parishes in, not from the final count
    none = np.zeros(len(n.t), bool)
    assert set(replay.cds_part(n, none)) == set(replay.cds_part(n, ~none))
    if first_count:
        counted = clock.counted_by(n.t.codes, "20:10")
        assert counted.sum() == 952
        cast = n.p.cast1
        assert cast[counted].sum() / cast.sum() == pytest.approx(first_count, abs=0.001)


# --- the needle ---


def test_the_lead_is_signed_towards_the_second_party_and_a_tie_counts_half():
    share = np.zeros((4, 9))
    share[:, 0], share[:, 1] = [0.30, 0.31, 0.32, 0.29], 0.30  # AD, PS
    z = np.zeros((4, 9), int)
    z[:, 0], z[:, 1] = [80, 81, 79, 82], 80
    lead = leads(share, z)["PS-AD"]
    assert lead["votes"][1] == pytest.approx(0.5)
    assert lead["votes"][3] == pytest.approx(0.625)  # ahead twice, level once
    assert lead["seats"][1] == pytest.approx(0.5)
    assert lead["seats"][3] == pytest.approx(0.625)
    assert lead["votes"][0] < lead["votes"][1] < lead["votes"][2]


def test_the_mean_lead_stays_inside_its_range_when_nearly_every_draw_agrees():
    # At 22:00 of 2019 most draws had PS 24 seats ahead and a few 25 or 26: a mean of 24.1 with a range of 24
    # to 24, which the page takes for a broken file.
    share, z = np.full((100, 9), 0.1), np.full((100, 9), 20)
    z[:, 0], z[:3, 0] = 82, 80  # AD
    z[:, 1] = 106  # PS
    assert (z[:, 0] - z[:, 1]).mean() < -24
    low, mean, high, _ = leads(share, z)["PS-AD"]["seats"]
    assert low == mean == high == -24


# --- the clock of 2019 ---


def test_the_2019_night_ends_with_every_parish_in():
    codes = transition(2015, 2019).codes
    times = clock.times()
    assert times[0] == "20:10"
    assert clock.minute("00:30") > clock.minute("23:55")
    assert clock.counted_by(codes, times[-1]).all()
    grows = [clock.counted_by(codes, t).sum() for t in times[::6]]
    assert grows == sorted(grows)
    assert sorted(clock.sequence(codes)) == list(range(len(codes)))


def test_a_parish_withdrawn_during_the_night_is_not_counted_until_it_is_back():
    d = clock.arrivals()
    back = d[d["in"] < 0].iloc[0]
    before = d[(d.code == back.code) & (d.minute < back.minute)]
    after = d[(d.code == back.code) & (d.minute > back.minute)]
    seen = lambda t: bool(clock.counted_by([back.code], t)[0])
    assert seen(before.time.iloc[-1])
    assert not seen(back.time)
    assert seen(after.time.iloc[-1])
