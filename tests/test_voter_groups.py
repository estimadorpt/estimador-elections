"""Who voted for whom in 2025 (src/voter_groups.py), on an invented survey and an invented exit poll."""

import numpy as np
import pandas as pd
import pytest

from src.simulator_groups_export import AGES, EDUCATION, OPTIONS, SEXES
from src.voter_groups import (
    BANDS,
    FITTED,
    GROUPS,
    LEVEL,
    PARTIES,
    SEX_BAND,
    VOTED,
    Voters,
    build,
    by_page_group,
    cross_table,
    origins,
    redraw,
    shares,
    with_totals,
)

PARTY = [OPTIONS.index(p) for p in PARTIES]


@pytest.fixture(scope="module")
def people():
    """600 invented respondents: everyone answers at random, the young more often from home."""
    rng = np.random.default_rng(1)
    age = rng.choice(AGES, 600)
    p = np.array([0.2, 0.18, 0.15, 0.04, 0.03, 0.03, 0.03, 0.02, 0.01, 0.03, 0.28])
    option = rng.choice(FITTED, 600, p=p / p.sum())
    option[(age == "18-24") & (rng.random(600) < 0.4)] = "ABS"
    return pd.DataFrame(
        {
            "option": option,
            "weight": rng.uniform(0.5, 1.5, 600),
            "female": rng.integers(0, 2, 600),
            "age": age,
            "education": rng.choice(EDUCATION, 600),
            "place": rng.integers(0, 40, 600),
        }
    )


@pytest.fixture(scope="module")
def poll():
    """An invented exit poll: IL does best among the young and the graduates, PS among the old."""
    base = np.array([0.32, 0.22, 0.22, 0.05, 0.04, 0.03, 0.02, 0.01])
    young = np.linspace(1, -1, 6)
    by_age = np.array(
        [
            base * np.exp(np.array([0, -0.5, 0.2, 0.8, 0.6, -0.2, 0.3, 0.2]) * y)
            for _ in SEXES
            for y in young
        ]
    )
    by_level = np.array(
        [
            base * np.exp(np.array([0.1, -0.3, -0.4, 0.9, 0.8, 0, 0.2, 0.1]) * k)
            for k in (-1, 0, 1)
        ]
    )
    return tuple(t / t.sum(1, keepdims=True) * 0.94 for t in (by_age, by_level))


@pytest.fixture(scope="module")
def voters(people, poll):
    return Voters(people, poll)


def test_the_table_keeps_the_census_and_every_official_count(voters):
    table = voters.estimate()
    assert table.shape == (20, len(GROUPS), len(OPTIONS)) and (table >= 0).all()
    np.testing.assert_allclose(table.sum(1), voters.official, rtol=1e-9)
    np.testing.assert_allclose(table.sum(2), voters.sizes, rtol=1e-5)
    # JPP stood in Madeira alone (and drew a few votes in the Azores).
    madeira = voters.names.index("Madeira")
    assert table[madeira, :, OPTIONS.index("JPP")].sum() > 10_000


@pytest.mark.parametrize("which,index", [(0, SEX_BAND), (1, LEVEL)])
def test_the_gaps_between_groups_are_the_exit_polls(voters, poll, which, index):
    cells = voters.estimate()[voters.mainland].sum(0)
    now = np.zeros((len(poll[which]), len(OPTIONS)))
    np.add.at(now, index, cells)
    now = now[:, PARTY] / now[:, :VOTED].sum(1, keepdims=True)
    # What is left of the poll is one factor a party (its official level) and one a group (room for
    # blank votes and small lists): who does better where is the poll's.
    factor = np.log(now / poll[which])
    factor -= factor.mean(0) + factor.mean(1, keepdims=True) - factor.mean()
    np.testing.assert_allclose(factor, 0, atol=1e-4)


def test_without_an_exit_poll_the_survey_gives_the_gaps(people, voters):
    alone = Voters(people)
    young = [i for i, (_, a, _) in enumerate(GROUPS) if a == "18-24"]
    away = shares(alone.estimate().sum(0))[:, -1]
    assert away[young].mean() > np.delete(away, young).mean() + 0.1
    data = build(alone, count=5)
    assert data["version"] == 1 and "precision" not in data
    assert not any("boca das urnas" in s for s in data["sources"])


def test_the_file_has_the_simulators_shape_and_margins_around_each_share(voters):
    data = build(voters, count=40)
    assert (data["sex"], data["age"], data["edu"]) == (SEXES, AGES, EDUCATION)
    assert data["options"] == OPTIONS and len(data["circles"]) == 20
    assert data["version"] == 2 and data["precision"]["bands"] == BANDS
    cells = np.array([c["cells"] for c in data["circles"]], float).sum(0)
    middle = 100 * shares(with_totals(by_page_group(cells)))
    low, high = (np.array(data["precision"][k]) for k in ("low", "high"))
    assert low.shape == high.shape == (84, len(OPTIONS)) and (low <= high).all()
    inside = (low - 0.5 <= middle) & (middle <= high + 0.5)
    assert inside.mean() > 0.95
    for stray in data["precision"]["district_stray"].values():
        assert set(stray) == {"sex", "age", "edu"} and min(stray.values()) > 0
    # Everyone together is the official result, which has no margin.
    assert (high[0] - low[0]).max() < 0.2
    first = np.array(data["precision"]["first"])
    assert first.shape == (84, len(PARTIES))
    np.testing.assert_allclose(first.sum(1), 1, atol=0.01)


def test_totals_come_before_the_groups_they_add_up():
    cells = np.random.default_rng(3).random((5, 36, 12))
    out = with_totals(cells).reshape(5, 3, 7, 4, 12)
    one = cells.reshape(5, 2, 6, 3, 12)
    np.testing.assert_allclose(out[:, 1:, 1:, 1:], one)
    np.testing.assert_allclose(out[:, 0, 0, 0], cells.sum(1))
    np.testing.assert_allclose(out[:, 2, 0, 3], one[:, 1, :, 2].sum(1))
    np.testing.assert_allclose(out[:, 0, 6, 0], one[:, :, 5].sum((1, 2)))


def test_a_redrawn_poll_moves_little_for_large_groups_and_more_for_small_ones(poll):
    rng = np.random.default_rng(0)
    table = poll[0]
    small, large = (
        np.std([redraw(table, np.full(12, n), rng) for _ in range(200)], axis=0).mean()
        for n in (400, 6400)
    )
    assert 2.5 < small / large < 5
    many = np.mean([redraw(table, np.full(12, 3000), rng) for _ in range(300)], axis=0)
    np.testing.assert_allclose(many, table, atol=0.004)


def test_everyone_of_65_or_more_is_one_band_on_the_page():
    cells = np.zeros((len(GROUPS), 2))
    cells[[GROUPS.index(("women", a, "basic")) for a in ("65-74", "75+")]] = 3
    page = by_page_group(cells)
    assert page.shape == (36, 2) and page.sum() == cells.sum()
    assert page[18 + 5 * 3, 0] == 6


def test_origins_are_shares_of_each_partys_votes():
    women, degree = SEXES.index("women"), EDUCATION.index("tertiary")
    chega, away = OPTIONS.index("CH"), OPTIONS.index("ABS")
    cells = np.ones((36, 12))
    cells[:, [chega, away]] = 0
    cells[(women * 6 + 1) * 3 + degree, chega] = 30  # women of 25 to 34 with a degree
    # Men of 65 or more without one.
    cells[((1 - women) * 6 + 5) * 3 + (degree + 1) % 3, chega] = 70
    cells[0, away] = 5
    out = origins(cells)
    assert out.shape == (1 + len(PARTIES) + 1, len(BANDS) + 2)
    of_chega = out[1 + PARTIES.index("CH")]
    np.testing.assert_allclose(of_chega, [0, 0.3, 0, 0, 0, 0.7, 0.3, 0.3])
    of_ps = out[1 + PARTIES.index("PS")]
    np.testing.assert_allclose(of_ps, [1 / 6] * 6 + [1 / 2, 1 / 3])
    # Ten other options hold sixty votes at each age.
    voters = np.array([60, 90, 60, 60, 60, 130]) / 460
    np.testing.assert_allclose(out[0, :6], voters)
    np.testing.assert_allclose(out[-1, :6], np.eye(6)[0])


def test_edges_that_disagree_with_nothing_leave_the_weights_alone():
    """With the group sizes and totals that the weights already give, the table is the weights'."""
    rng = np.random.default_rng(2)
    weights = rng.uniform(0.5, 1.5, (len(GROUPS), len(OPTIONS)))
    weights /= weights.sum(1, keepdims=True)
    sizes = rng.uniform(100, 200, (3, len(GROUPS)))
    official = sizes @ weights
    table = cross_table(weights, sizes, official, np.array([True, True, False]))
    np.testing.assert_allclose(table, sizes[:, :, None] * weights[None], rtol=1e-6)
