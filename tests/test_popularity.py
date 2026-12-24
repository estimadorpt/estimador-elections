"""The ratings of governments, Presidents and leaders: reading the answers, and one line from every
firm. All figures here are invented."""

import numpy as np
import pandas as pd
import pytest

from src import popularity as pop


def sides(answers):
    return pop.two_sides({pop._plain(k): v for k, v in answers.items()})


@pytest.mark.parametrize(
    "answers, want",
    [
        ({"Positiva": 40, "Negativa": 30, "Ns/Nr": 30}, (40, 30)),
        (
            {"Muito boa": 5, "Boa": 30, "Nem boa nem má": 20, "Má": 25, "Muito má": 10},
            (35, 35),
        ),
        # "Positivo" beside "Muito positivo" is one part of the side, not the whole of it
        (
            {"Muito positivo": 6, "Positivo": 50, "Negativo": 30, "Muito negativo": 4},
            (56, 34),
        ),
        # the pollster's own sum beside its parts counts once
        (
            {"Boa / Muito boa": 35, "Boa": 30, "Muito boa": 5, "Má / Muito má": 40},
            (35, 40),
        ),
        (
            {"Avaliações 0 a 7": 50, "Avaliações 8 a 13": 30, "Avaliações 14 a 20": 20},
            (20, 50),
        ),
        ({"1- Aprova (%)": 45, "2- Desaprova (%)": 35, "Ns": 20}, (45, 35)),
        ({"Ana Silva: Positiva": 41, "Ana Silva: Negativa": 39}, (41, 39)),
        ({"Conhece": 80, "Não conhece": 20}, None),
        ({"Positiva": 40, "Ns/Nr": 60}, None),
    ],
)
def test_two_sides(answers, want):
    assert sides(answers) == want


def test_marks_from_0_to_10():
    marks = {str(m): 5.0 for m in range(1, 10)}
    ends = {"0 - Muito negativa": 10.0, "10 - Muito positiva": 20.0}
    assert sides({**marks, **ends}) == (40, 30)
    # the ends written with a colon, or by their name alone
    assert sides({**marks, "0:Muito Negativo": 10.0, "10:Muito Positivo": 20.0}) == (
        40,
        30,
    )
    low = {f"{m} -": 5.0 for m in range(2, 10)}
    assert sides(
        {"10 - Desempenho Positivo": 20.0, **low, "Desempenho Negativo": 10.0}
    ) == (40, 25)


def invented(seed=1, months=60):
    """Two people rated by three firms; the third pulls every rating halfway to the middle."""
    rng = np.random.default_rng(seed)
    level = {
        "A": 0.8 + np.cumsum(rng.normal(0, 0.1, months)),
        "B": -0.9 + np.cumsum(rng.normal(0, 0.1, months)),
    }
    rows = []
    for person, first in (("A", 0), ("B", months)):
        for m in range(months):
            for firm, lean, slope in (
                ("x", 0.2, 1.0),
                ("y", -0.2, 1.0),
                ("z", 0.0, 0.5),
            ):
                if rng.random() < 0.6:
                    logit = lean + slope * level[person][m] + rng.normal(0, 0.12)
                    day = pd.Timestamp(2009, 1, 15) + pd.DateOffset(months=first + m)
                    rows.append((person, firm, day, float(pop._share(logit))))
    ratings = pd.DataFrame(rows, columns=["person", "firm", "date", "good"])
    return ratings, {p: pop._share(v) for p, v in level.items()}


def test_one_line_from_every_firm():
    ratings, level = invented()
    fitted = pop.levels(ratings)
    firms = fitted.firms.set_index("firm")
    # the firm that spreads its ratings less is found, and the lean of the others
    assert firms.slope["z"] < 0.7 * firms.slope[["x", "y"]].min()
    assert firms.lean["x"] - firms.lean["y"] == pytest.approx(10, abs=3)
    found = fitted.months.sort_values(["person", "month"])
    truth = np.concatenate([level["A"], level["B"]])
    near = found.set_index(["person", "month"]).good
    true = pd.Series(
        truth, index=[("A", m) for m in range(60)] + [("B", 60 + m) for m in range(60)]
    )
    miss = near - true.reindex(near.index)
    # the scale itself is the average firm's, so the two people may both sit a little closer or wider
    assert np.corrcoef(near, true.reindex(near.index))[0, 1] > 0.98
    assert miss.abs().mean() < 6
    assert (found.lo < found.good).all() and (found.good < found.hi).all()


def test_a_poll_that_asks_twice_counts_once(tmp_path):
    base = {
        "main_print": "yes",
        "figure": "share",
        "kind": "government",
        "period": None,
        "pollster": "x",
        "fieldwork_end": "2012-03-10",
        "person": None,
    }
    rows = [
        {**base, "rating": "p-1", "line": "Bom", "value": 30},
        {**base, "rating": "p-1", "line": "Mau", "value": 70},
        {**base, "rating": "p-2", "line": "Mais positivas que negativas", "value": 40},
        {**base, "rating": "p-2", "line": "Mais negativas que positivas", "value": 60},
        {**base, "rating": "p-3", "line": "Bom", "value": 90, "period": "whole_term"},
        {**base, "rating": "p-3", "line": "Mau", "value": 10, "period": "whole_term"},
        {**base, "rating": "p-4", "line": "Bom", "value": 90, "main_print": "no"},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "ratings_long.csv", index=False)
    read = pop.read_ratings(str(tmp_path))
    assert read[["person", "firm", "good"]].values.tolist() == [
        ["Pedro Passos Coelho", "x", 35.0]
    ]


def test_the_rating_when_a_vote_came():
    line = [
        {"month": m, "good": g, "lo": g - 5, "hi": g + 5}
        for m, g in (("2015-06", 30), ("2015-08", 32), ("2015-10", 34), ("2015-11", 60))
    ]
    held = {"person": "P", "party": "AD", "start": "2011-06-21", "end": "2015-11-26"}
    governments = {"holders": [{**held, "line": line}]}
    votes = [
        {"date": "2015-10-04", "party": "AD", "change": -3.0},
        {"date": "2014-01-05", "party": "AD", "change": 1.0},  # no rating near it
    ]
    assert pop.before_votes(governments, votes) == [
        {"date": "2015-10-04", "party": "AD", "change": -3.0, "person": "P"}
        | {"good": 34, "lo": 29, "hi": 39}
    ]


def test_leaders_today():
    rows = []
    for m in range(20):
        day = pd.Timestamp(2025, 1, 10) + pd.DateOffset(months=m)
        for person, good in (("New", 45.0), ("Gone", 30.0), ("Unknown", 50.0)):
            if person == "Gone" and m > 10:
                continue
            for firm, lean in (("x", 2.0), ("y", -2.0)):
                rows.append((person, firm, day, good + lean))
    ratings = pd.DataFrame(rows, columns=["person", "firm", "date", "good"])
    out = pop.leaders_today(ratings, {"New": "PS", "Gone": "AD"})
    assert [r["person"] for r in out] == ["New"]
    assert out[0]["month"] == "2026-08" and out[0]["ratings"] == 40
    assert out[0]["good"] == pytest.approx(45, abs=2)
    assert out[0]["before"] == pytest.approx(45, abs=2)
