"""Who voted for whom in 2025: residents by sex, age, education and district, and what they did.

One table answers it: for each of the 20 domestic districts, 42 groups (sex by seven age bands by
three education levels) by twelve options (the ten lists of the simulator, blank or null, stayed at
home). It is the cross-table that agrees with everything known about its edges:

* the size of each group in each district: Censos 2021, Portuguese citizens aged 18 and over;
* the official result of each district in 2025, abstention being the residents who did not vote;
* how each sex and age, and each level of education, voted on the mainland: the exit poll of
  18 May 2025, as shares of the group's voters. Every party's shares are first scaled so that they
  add up to its official mainland result, so the poll says who voted for whom and never how many;
* who stayed at home, and how people of 65 to 74 differ from those of 75 or more: the Estudo
  Eleitoral Português 2024 (ICS), which asked the abstainers too.

Inside those edges the effects of sex and age and of education add up on the logit scale. The six
waves of the survey since 2009 (7,283 people) back that: beyond added effects, the groups stray by
0.05 to 0.2 on that scale (`STRAY`), and the margins allow for it.

`draws` repeats the whole calculation with the survey resampled by municipality, the exit poll
redrawn with a design effect of four, and each group moved by `STRAY`; the 5th and 95th percentiles
are the 90% margins the site prints.

Neither source is in this repository. The survey is licensed by ICS for non-commercial use, and the
exit poll's table comes from the pollster's deposit with ERC. Without the exit poll the gaps come from
the survey alone, which has 10 to 19 voters of each small party: `python -m src.voter_groups` says so.

Usage: python -m src.voter_groups --survey EEP_2002-2024.dta --exit-poll groups.csv \\
    --out ../estimador-web/public/data/elections/parliamentary-2025/simulator-groups.json
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.simulator_export import LISTS, parish_lists
from src.simulator_groups_export import AGES, EDUCATION, OPTIONS, SEXES

CENSUS = os.path.join(
    os.path.dirname(__file__), "..", "data", "census_voter_groups_2021.csv"
)
ISLANDS = ("Açores", "Madeira")
PARTIES = ["AD", "PS", "CH", "IL", "L", "CDU", "BE", "PAN"]
# The page's age bands: the exit poll has one for everyone of 65 or more.
BANDS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
VOTED = len(OPTIONS) - 1  # the options before ABS

GROUPS = [(s, a, e) for s in SEXES for a in AGES for e in EDUCATION]
SEX_BAND = np.array([SEXES.index(s) * 6 + min(AGES.index(a), 5) for s, a, _ in GROUPS])
LEVEL = np.array([EDUCATION.index(e) for *_, e in GROUPS])
# The page's 36 groups: sex, then band, then education.
PAGE_GROUP = SEX_BAND * 3 + LEVEL

# Survey codes. AD is PSD, CDS and PPM in any combination; CDU is PCP, PEV and their list.
SURVEY_LIST = {
    13: "CH",
    7: "PS",
    16: "IL",
    15: "L",
    1: "BE",
    14: "PAN",
    91: "BLANK_NULL",
    92: "ABS",
    **dict.fromkeys((2, 6, 29, 32, 33, 35, 36), "AD"),
    **dict.fromkeys((3, 4, 5), "CDU"),
}
# JPP stands in Madeira alone, outside the survey: it takes the small lists' flat pattern.
FITTED = [o for o in OPTIONS if o != "JPP"]
# How far a group strays from added effects, on the logit scale (Laplace marginal likelihood of
# random group effects, waves 2009 to 2024: PS 0.05, AD 0.2, left 0.1, Chega 0.15, abstention 0.1).
STRAY = {"AD": 0.2, "PS": 0.05, "ABS": 0.1}
STRAY_OTHERS = 0.15
# How far the gaps between groups differ from one district to the next, on the same scale (lasting
# district effects in the six waves: 0.05 to 0.15 by sex, by age and by education, half of it for
# staying at home). The site widens a district's margins by it. Nobody asked JPP's voters, so its
# gaps may be as large as those of any other party: here, the middle one of the eight.
DISTRICT_STRAY = {
    "parties": {"sex": 0.1, "age": 0.15, "edu": 0.15},
    "ABS": {"sex": 0.05, "age": 0.07, "edu": 0.07},
    "JPP": {"sex": 0.17, "age": 0.6, "edu": 0.4},
}
EXIT_POLL_N = 35_022
DESIGN_EFFECT = 4.0
SOURCES = [
    "Censos 2021 (INE): cidadãos portugueses residentes com 18 ou mais anos, por sexo, idade e escolaridade",
    "Resultados oficiais de 2025 por círculo",
    "Sondagem à boca das urnas de 18 de maio de 2025 (CESOP, Universidade Católica, para a RTP): diferenças entre grupos",
    "Estudo Eleitoral Português 2024 (ICS): quem não votou",
]


def design(female, age, education) -> np.ndarray:
    """An intercept, women, the ages against 35-44, two levels of education against basic.

    People of 75 or more are those of 65 or more plus a step of their own, whose prior is narrow.
    """
    age, education = np.asarray(age), np.asarray(education)
    columns = [np.ones(len(age)), np.asarray(female, float)]
    columns += [(age == a).astype(float) for a in ("18-24", "25-34", "45-54", "55-64")]
    columns += [np.isin(age, ["65-74", "75+"]).astype(float)]
    columns += [(education == e).astype(float) for e in EDUCATION[1:]]
    columns += [(age == "75+").astype(float)]
    return np.column_stack(columns)


# The prior's standard deviation for each column of `design`: none for the intercept.
PRIOR = np.array([np.inf, 1, 1, 1, 1, 1, 1, 1, 1, 0.3])


def fit_logit(x, y, w, start=None) -> np.ndarray:
    """A multinomial logit against the first option, with a normal prior (`PRIOR`) on every slope."""
    terms, options = x.shape[1], y.shape[1]
    penalty = 1 / PRIOR**2

    def loss(theta):
        b = np.c_[np.zeros(terms), theta.reshape(terms, options - 1)]
        eta = x @ b
        eta -= eta.max(1, keepdims=True)
        p = np.exp(eta)
        p /= p.sum(1, keepdims=True)
        value = -(w[:, None] * y * np.log(p + 1e-300)).sum()
        value += 0.5 * (penalty[:, None] * b**2).sum()
        gradient = x.T @ (w[:, None] * (p - y)) + penalty[:, None] * b
        return value, gradient[:, 1:].ravel()

    first = np.zeros(terms * (options - 1)) if start is None else start
    return minimize(
        loss, first, jac=True, method="L-BFGS-B", options={"maxiter": 3000}
    ).x


def pattern(theta) -> np.ndarray:
    """The survey's group pattern as weights, groups by OPTIONS; only their ratios matter."""
    x = design(
        [s == "women" for s, *_ in GROUPS],
        [a for _, a, _ in GROUPS],
        [e for *_, e in GROUPS],
    )
    b = np.c_[
        np.zeros(x.shape[1]), np.asarray(theta).reshape(x.shape[1], len(FITTED) - 1)
    ]
    b[1:, FITTED.index("OUT")] = 0.0  # one respondent: no pattern for the small lists
    eta = pd.DataFrame(x @ b, columns=FITTED)
    eta["JPP"] = eta["OUT"]
    eta = eta[OPTIONS].to_numpy()
    return np.exp(eta - eta.max(1, keepdims=True))


def _scaled(shares, voters, official) -> np.ndarray:
    """The exit poll's votes: each party scaled to its official total, each group keeping room for the rest."""
    votes = shares * voters[:, None]
    for _ in range(200):
        factor = official / votes.sum(0)
        votes = votes * factor
        room = np.minimum(1.0, 0.985 * voters / votes.sum(1))
        votes = votes * room[:, None]
        if np.abs(factor - 1).max() < 1e-10 and room.min() == 1.0:
            break
    return votes


def cross_table(
    weights, sizes, official, mainland, exit_poll=None, rounds=2000, tol=1e-7
) -> np.ndarray:
    """Residents by district, group and option: the table nearest `weights` that has the census
    group sizes, each district's official counts and, on the mainland, the exit poll's gaps.

    `sizes` is districts by groups, `official` districts by options (ABS included, so both have the
    same total). `exit_poll` is a pair of shares of voters: 12 rows of sex and band, 3 of education.
    """
    x = sizes[:, :, None] * (weights / weights.sum(1, keepdims=True))[None]
    parties = [OPTIONS.index(p) for p in PARTIES]
    rest = [i for i in range(VOTED) if i not in parties]
    totals = official[mainland][:, parties].sum(0)
    edges = (
        []
        if exit_poll is None
        else [(SEX_BAND, exit_poll[0], 12), (LEVEL, exit_poll[1], 3)]
    )
    for _ in range(rounds):
        before = x.copy()
        x *= (official / np.maximum(x.sum(1), 1e-9))[:, None, :]
        for index, shares, rows in edges:
            now = np.zeros((rows, len(OPTIONS)))
            np.add.at(now, index, x[mainland].sum(0))
            voters = now[:, :VOTED].sum(1)
            votes = _scaled(shares, voters, totals)
            factor = np.ones_like(now)
            factor[:, parties] = votes / now[:, parties]
            factor[:, rest] = ((voters - votes.sum(1)) / now[:, rest].sum(1))[:, None]
            x *= factor[index][None]
        x *= (sizes / x.sum(2))[:, :, None]
        if np.abs(x - before).max() < tol * sizes.max():
            break
    # The last word is the official count's.
    return x * (official / np.maximum(x.sum(1), 1e-9))[:, None, :]


def census() -> tuple[list[str], np.ndarray]:
    """The districts, and the Portuguese citizens of 18 or more in each by group (Censos 2021)."""
    table = pd.read_csv(CENSUS).set_index(["district", "sex", "age", "edu"])[
        "residents_2021"
    ]
    names = sorted(table.index.get_level_values(0).unique())
    return names, np.array([[table[(d, *g)] for g in GROUPS] for d in names])


def official_counts(names, sizes) -> np.ndarray:
    """Each district's 2025 votes by option; ABS is the residents who did not vote."""
    votes = parish_lists(2025).groupby("circle")[LISTS + ["voters"]].sum().loc[names]
    votes["BLANK_NULL"] = votes["voters"] - votes[LISTS].sum(axis=1)
    votes["ABS"] = sizes.sum(1) - votes["voters"].to_numpy(float)
    if (votes["ABS"] <= 0).any():
        raise AssertionError("a district with more voters than residents")
    return votes[OPTIONS].to_numpy(float)


def survey(path: str) -> pd.DataFrame:
    """The 2024 wave on the mainland, whoever said how they voted or that they did not: option, weight, group, place."""
    import pyreadstat

    columns = [
        "ano",
        "Q21_1",
        "Q21_2",
        "Q4_1",
        "Q42_1",
        "Q43",
        "Q44_2",
        "Q56_1",
        "Q5_1",
    ]
    d, _ = pyreadstat.read_dta(path, usecols=columns)
    d = d[(d.ano.astype(int) == 2024) & d.Q56_1.between(1, 5)]
    small = d.Q21_2.between(8, 90) & ~d.Q21_2.isin(list(SURVEY_LIST))
    voted = d.Q21_2.map(SURVEY_LIST).where(~small, "OUT")
    unknown = d.Q21_1.isin([98, 99]) | d.Q21_1.isna()
    ages = pd.cut(
        d.Q42_1.where(d.Q42_1.between(18, 110)),
        [18, 25, 35, 45, 55, 65, 75, 200],
        right=False,
        labels=AGES,
    )
    out = pd.DataFrame(
        {
            "option": np.where(d.Q21_1 == 5, voted, np.where(unknown, None, "ABS")),
            "weight": d.Q4_1.to_numpy(),
            "female": d.Q43.map({1: 0, 2: 1}).to_numpy(),
            "age": ages.astype(object).to_numpy(),
            "education": d.Q44_2.map(dict(enumerate(EDUCATION, start=1))).to_numpy(),
            "place": d.Q5_1.to_numpy(),
        }
    )
    return out.dropna().reset_index(drop=True)


def official_weights(option, weight, result: pd.Series) -> np.ndarray:
    """The survey's weights times one factor an option, so that the sample gives the official result."""
    weight = pd.Series(np.asarray(weight, float), index=np.asarray(option))
    share = weight.groupby(level=0).sum() / weight.sum()
    factor = (result / share).replace(np.inf, 0.0)
    w = weight.to_numpy() * factor.reindex(weight.index).to_numpy()
    return w / w.mean()


def result_2024(mainland_residents: float) -> pd.Series:
    """The mainland's 2024 result as shares of its resident citizens."""
    parishes = parish_lists(2024)
    votes = parishes[~parishes.circle.isin(ISLANDS)][LISTS + ["voters"]].sum()
    votes["OUT"] += votes["JPP"]
    votes["BLANK_NULL"] = votes["voters"] - votes[LISTS].sum() + votes["JPP"]
    votes["ABS"] = mainland_residents - votes["voters"]
    return votes[FITTED] / mainland_residents


def exit_poll(path: str) -> tuple[np.ndarray, np.ndarray]:
    """The 2025 exit poll's shares of each group's voters: sex by band, and education."""
    d = pd.read_csv(path)
    sex = {"men": "male", "women": "female"}
    level = {
        "basic": "below_secondary",
        "secondary": "secondary",
        "tertiary": "tertiary",
    }
    age = d[d.table == "vote_by_sex_age"].pivot_table(
        index=["sex", "age"], columns="party", values="pct_of_group_voters"
    )
    education = d[d.table == "vote_by_education"].pivot_table(
        index="education", columns="party", values="pct_of_group_voters"
    )
    by_age = age.loc[[(sex[s], b) for s in SEXES for b in BANDS], PARTIES]
    by_level = education.loc[[level[e] for e in EDUCATION], PARTIES]
    return by_age.to_numpy() / 100, by_level.to_numpy() / 100


def redraw(shares, sizes, rng) -> np.ndarray:
    """An exit poll table as another sample would have given it: rounding undone, then sampling with the design effect."""
    n = np.maximum(sizes, 1.0)[:, None] / DESIGN_EFFECT
    loose = np.maximum(shares + rng.uniform(-0.005, 0.005, shares.shape), 0.001)
    rest = np.maximum(1 - loose.sum(1, keepdims=True), 0.01)
    draw = rng.standard_gamma(np.c_[loose, rest] * n)
    return (draw / draw.sum(1, keepdims=True))[:, : shares.shape[1]]


class Voters:
    """The inputs of one table, so that the estimate and its draws share them."""

    def __init__(self, people=None, poll=None):
        self.names, self.sizes = census()
        self.official = official_counts(self.names, self.sizes)
        self.mainland = np.array([d not in ISLANDS for d in self.names])
        self.poll = poll
        self.people = people
        self.x = design(people.female, people.age, people.education)
        self.y = np.zeros((len(people), len(FITTED)))
        self.y[np.arange(len(people)), [FITTED.index(o) for o in people.option]] = 1
        self.result_2024 = result_2024(self.sizes[self.mainland].sum())
        self.theta = self._fit(people.weight)

    def _fit(self, weight, start=None) -> np.ndarray:
        w = official_weights(self.people.option, weight, self.result_2024)
        return fit_logit(self.x, self.y, w, start)

    def estimate(self) -> np.ndarray:
        return cross_table(
            pattern(self.theta), self.sizes, self.official, self.mainland, self.poll
        )

    def _poll_sizes(self, table) -> tuple[np.ndarray, np.ndarray]:
        """How many of the poll's voters each row holds, taking its voters to be spread like the table's."""
        voters = table[self.mainland][:, :, :VOTED].sum((0, 2))
        voters = voters / voters.sum() * EXIT_POLL_N
        return np.bincount(SEX_BAND, voters), np.bincount(LEVEL, voters)

    def draws(self, table, count, seed=0) -> np.ndarray:
        """The mainland and islands together, `count` times: draws by page group by option."""
        rng = np.random.default_rng(seed)
        places = self.people.place.to_numpy()
        codes, where = np.unique(places, return_inverse=True)
        stray = np.array([STRAY.get(o, STRAY_OTHERS) for o in OPTIONS])
        sizes = self._poll_sizes(table)
        out = np.empty((count, 36, len(OPTIONS)))
        for i in range(count):
            luck = np.bincount(
                rng.integers(len(codes), size=len(codes)), minlength=len(codes)
            )[where]
            theta = self._fit(self.people.weight * luck, start=self.theta)
            weights = pattern(theta) * np.exp(
                rng.normal(size=(len(GROUPS), len(OPTIONS))) * stray
            )
            poll = self.poll and tuple(
                redraw(s, n, rng) for s, n in zip(self.poll, sizes)
            )
            x = cross_table(weights, self.sizes, self.official, self.mainland, poll)
            out[i] = by_page_group(x.sum(0))
        return out


def by_page_group(cells) -> np.ndarray:
    """42 groups by option added up to the page's 36, where everyone of 65 or more is one band."""
    out = np.zeros((36, cells.shape[-1]))
    np.add.at(out, PAGE_GROUP, cells)
    return out


def shares(cells) -> np.ndarray:
    """What the page prints of each group: each option as a share of its voters, and ABS of its residents."""
    voters = cells[..., :VOTED].sum(-1, keepdims=True)
    away = cells[..., VOTED:] / cells.sum(-1, keepdims=True)
    return np.concatenate([cells[..., :VOTED] / voters, away], axis=-1)


def origins(cells) -> np.ndarray:
    """Where the votes come from: everyone's, each party's, and those who stayed at home (rows), by
    how much of them is of each age band, women and graduates (columns)."""
    voters = cells[..., :VOTED].sum(-1, keepdims=True)
    lists = cells[..., [OPTIONS.index(p) for p in [*PARTIES, "ABS"]]]
    people = np.concatenate([voters, lists], axis=-1)
    people = people.reshape(
        *cells.shape[:-2], len(SEXES), len(BANDS), len(EDUCATION), -1
    )
    ages = people.sum((-4, -2))
    women = people[..., [SEXES.index("women")], :, :, :].sum((-3, -2))
    graduates = people[..., [EDUCATION.index("tertiary")], :].sum((-4, -3))
    parts = np.concatenate([ages, women, graduates], axis=-2)
    return np.swapaxes(parts / ages.sum(-2, keepdims=True), -1, -2)


def with_totals(cells) -> np.ndarray:
    """The 36 groups and everything they add up to: 84 rows, sex (both first) by age (all first) by
    education (all first)."""
    out = cells.reshape(*cells.shape[:-2], len(SEXES), len(BANDS), len(EDUCATION), -1)
    for axis in (-4, -3, -2):
        out = np.concatenate([out.sum(axis, keepdims=True), out], axis=axis)
    return out.reshape(*cells.shape[:-2], -1, cells.shape[-1])


def precision(draws) -> dict:
    """The page's margins, from the draws of its 36 groups for the whole country.

    `low` and `high` are the 5th and 95th percentiles of `shares`, in percent, and `first` is how
    often each party leads: one row for each of the 84 groups of `with_totals`. `origins` holds the
    percentiles of `origins`, and `district_stray` what a single district adds to a group's margin.
    """
    groups = with_totals(draws)
    low, high = np.percentile(100 * shares(groups), [5, 95], axis=0)
    from_low, from_high = np.percentile(100 * origins(draws), [5, 95], axis=0)
    leader = groups[..., [OPTIONS.index(p) for p in PARTIES]].argmax(-1)
    first = (leader[..., None] == np.arange(len(PARTIES))).mean(0)

    def rows(values, digits):
        return [[round(float(v), digits) for v in row] for row in values]

    return {
        "level": 0.9,
        "bands": BANDS,
        "parties": PARTIES,
        "low": rows(low, 1),
        "high": rows(high, 1),
        "first": rows(first, 3),
        "origins": {"low": rows(from_low, 1), "high": rows(from_high, 1)},
        "district_stray": DISTRICT_STRAY,
    }


def build(voters: Voters, count: int) -> dict:
    """The site's file: the table by district (as the simulator reads it) and the margins of the page."""
    table = voters.estimate()
    circles = [
        {"name": name, "cells": [[int(round(v)) for v in row] for row in cells]}
        for name, cells in zip(voters.names, table)
    ]
    data = {
        "version": 2 if voters.poll else 1,
        "election": "2025-05-18",
        "generated": date.today().isoformat(),
        "sources": SOURCES if voters.poll else SOURCES[:2] + SOURCES[3:],
        "sex": SEXES,
        "age": AGES,
        "edu": EDUCATION,
        "options": OPTIONS,
        "circles": circles,
    }
    if voters.poll and count:
        data["precision"] = precision(voters.draws(table, count))
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--survey", required=True, help="EEP_2002-2024.dta (ICS, non-commercial)"
    )
    ap.add_argument(
        "--exit-poll",
        help="the 2025 exit poll's shares by sex and age and by education",
    )
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--out", default="outputs/simulator/simulator-groups.json")
    args = ap.parse_args(argv)
    if not args.exit_poll:
        print("no exit poll: the gaps come from the survey alone, and no margins")
    voters = Voters(
        survey(args.survey), exit_poll(args.exit_poll) if args.exit_poll else None
    )
    data = build(voters, args.draws)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {args.out}: {os.path.getsize(args.out) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
