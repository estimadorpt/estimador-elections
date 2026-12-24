"""How governments, Presidents and party leaders have been rated since 2009: popularity.json.

    python -m src.popularity ~/code/estimador-data/data/polls/erc_ratings --out popularity.json

The input is the released set of ratings in the polls deposited at the ERC (its README says what each
column is). Every rating is read as one number: of 100 people who judge the government or the person
well or badly, how many judge well. People in the middle and people with no opinion are left out, since
the firms offer them in different ways ("nem boa nem má", "assim-assim", or nothing at all).

The firms do not agree on the level, and some spread their ratings less than others: high where the
rest are low and low where they are high. So each firm has a lean and a slope of its own, and what is
left is one level a month for each government or person, which moves by small steps (a random walk). All
on the log-odds, with normal errors: once the sizes are chosen the answer is exact, with no sampling.
The sizes (the steps, the leans, the noise) and the slopes are the ones that make the ratings likeliest.

    governments, presidents   a level a month with its 90% margin, and the ratings behind it
    votes                     the government's rating when each election came, and how its party did
    leaders                   the party leaders today and a year before

"Governments" are told apart by their Prime Minister. The question about the Prime Minister alone is
not used: for ten years one firm asked it, so its level then cannot be told from that firm's own way of
asking. The election model does not read any of this.

The file is what estimador.pt/eleicoes/popularidade draws, on the site since the owner's yes of 24
December 2026. The daily job does not write it: after a new release of ratings, run the command above
with `--out ../estimador-web/public/data/elections/popularity.json` and commit the file there. The
released ratings themselves stay in estimador-data's ignored `data/`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCHEMA = 1
MIN_RATINGS = 5  # of a firm, to know how it leans
MIN_LEADER = 3  # of a leader, to be shown
SLOPE_SD = 0.3  # how far a firm's slope may be from 1 (on its logarithm)
MARGIN = 1.645  # 90%
LEADERS_SINCE = 24  # months of ratings behind "the leaders today"
LEADER_FRESH = 4  # months: a leader with no newer rating is not shown
VOTE_WITHIN = (
    3  # months before an election in which the government's rating still counts for it
)

# Prime Ministers, the parties of their governments (PàF counts as AD, as in the model) and their terms.
GOVERNMENTS = (
    ("José Sócrates", "PS", "2005-03-12", "2011-06-21"),
    ("Pedro Passos Coelho", "AD", "2011-06-21", "2015-11-26"),
    ("António Costa", "PS", "2015-11-26", "2024-04-02"),
    ("Luís Montenegro", "AD", "2024-04-02", None),
)
PRESIDENTS = (
    ("Aníbal Cavaco Silva", None, "2006-03-09", "2016-03-09"),
    ("Marcelo Rebelo de Sousa", None, "2016-03-09", "2026-03-09"),
    ("António José Seguro", None, "2026-03-09", None),
)
# Who leads each party now. CDS runs with PSD in AD, so its leader stands under CDS.
LEADERS = {
    "José Luís Carneiro": "PS",
    "André Ventura": "CH",
    "Luís Montenegro": "AD",
    "Mariana Leitão": "IL",
    "Jorge Pinto": "L",
    "Paulo Raimundo": "CDU",
    "José Manuel Pureza": "BE",
    "Inês Sousa Real": "PAN",
    "Nuno Melo": "CDS",
}

# ----------------------------------------------------------------------------------------
# One number from the answers of a rating
# ----------------------------------------------------------------------------------------

# Answers that stand for a whole side, and answers that are one of its two parts, as `_plain` leaves
# them. "Positiva" is the whole side unless "muito positiva" is printed beside it.
WHOLE = {
    "for": "avaliacao positiva|atuacao positiva|desempenho positivo|aprova|1 aprova|1 00 aprova"
    "|avaliam a atuacao do pr como boa|mais positivas que negativas|boa / muito boa|boa/ muito boa|muito boa boa|bom/muito bom"
    "|muito bom bom|avaliam o desempenho do governo como positivo|ava 14 a 20|avaliacoes 14 a 20",
    "against": "avaliacao negativa|atuacao negativa|desempenho negativo|desaprova|2 desaprova"
    "|2 00 desaprova|avaliam a atuacao do pr como ma|mais negativas que positivas|ma / muito ma|ma /muito ma|muito ma ma|mau/muito mau"
    "|muito mau mau|avaliam o desempenho do governo como negativo|ava 0 a 7|avaliacoes 0 a 7",
}
PARTS = {
    "for": "positiva|positivo|muito positiva|muito positivo|bem|muito bem|atuado bem|atuado muito bem"
    "|boa|muito boa|bom|muito bom|4 bom|5 muito bom|3 boa|4 muito boa|4 boa|5 muito boa"
    "|satisfeito|mais ou menos satisfeito|muito satisfeito",
    "against": "negativa|negativo|muito negativa|muito negativo|mal|muito mal|atuado mal|atuado muito mal"
    "|ma|muito ma|mau|muito mau|1 muito mau|2 mau|1 muito ma|2 ma"
    "|insatisfeito|mais ou menos insatisfeito|muito insatisfeito",
}
WHOLE, PARTS = (
    {side: set(words.split("|")) for side, words in group.items()}
    for group in (WHOLE, PARTS)
)


def _plain(line: str) -> str:
    """The answer without accents, signs, "(%)" or a name before a colon (a mark there stays)."""
    text = unicodedata.normalize("NFKD", str(line)).encode("ascii", "ignore").decode()
    text = re.sub(r"\(%\)|%", "", text.lower())
    text = re.sub(r"^[^:0-9]*:", "", text)
    return re.sub(r"[^a-z0-9/]+", " ", text).strip()


def two_sides(answers: Dict[str, float]) -> Optional[Tuple[float, float]]:
    """(for, against), in per cent of everyone asked, from the printed answers (their text as `_plain`
    leaves it); None when they do not say."""
    marks = {
        int(m[0]): share
        for text, share in answers.items()
        if (m := re.match(r"\d+(?= |$)", text)) and int(m[0]) <= 10
    }
    scale = (
        len(marks) >= 9 and max(marks) >= 9
    )  # marks from 0 or 1 to 10: 5 is the middle
    sides = []
    for side in ("for", "against"):
        whole = [share for text, share in answers.items() if text in WHOLE[side]]
        parts = [share for text, share in answers.items() if text in PARTS[side]]
        if scale:  # an end of the scale may be printed by its name alone
            inside = [m > 5 if side == "for" else m < 5 for m in marks]
            named = sum(whole) + sum(parts)
            sides.append(named + sum(np.array(list(marks.values()))[inside]))
        elif whole or parts:
            sides.append(whole[0] if whole else sum(parts))
        else:
            return None
    return float(sides[0]), float(sides[1])


def _in_office(day: pd.Timestamp, terms: Sequence[tuple]) -> Optional[str]:
    for person, _, opened, closed in terms:
        if str(day.date()) >= opened and (closed is None or str(day.date()) < closed):
            return person
    return None


def read_ratings(folder: str) -> pd.DataFrame:
    """One row for each person (or government), firm and last day of fieldwork: kind, person, firm,
    date, good (of 100 who judge well or badly). A poll that asks twice counts once, by the mean.
    """
    rows = pd.read_csv(os.path.join(folder, "ratings_long.csv"), low_memory=False)
    rows = rows[
        (rows["main_print"] == "yes")
        & (rows["figure"] == "share")
        & rows["kind"].isin(["government", "president", "leader"])
        & (rows["period"] != "whole_term")
    ]
    out = []
    for _, lines in rows.groupby("rating", sort=False):
        first, day = lines.iloc[0], pd.Timestamp(lines["fieldwork_end"].iloc[0])
        person = {
            "government": lambda: _in_office(day, GOVERNMENTS),
            "president": lambda: _in_office(day, PRESIDENTS),
            "leader": lambda: first["person"],
        }[first["kind"]]()
        answers = dict(zip(lines["line"].map(_plain), lines["value"].astype(float)))
        sides = two_sides({k: v for k, v in answers.items() if v == v})
        if sides is None or sum(sides) <= 0 or not isinstance(person, str):
            continue
        good = 100 * sides[0] / sum(sides)
        out.append((first["kind"], person, first["pollster"], day, good))
    key = ["kind", "person", "firm", "date"]
    return (
        pd.DataFrame(out, columns=key + ["good"])
        .groupby(key, as_index=False)["good"]
        .mean()
    )


# ----------------------------------------------------------------------------------------
# One line from every firm
# ----------------------------------------------------------------------------------------


@dataclass
class Levels:
    months: pd.DataFrame  # person, month (0 = January 2009), good, lo, hi
    firms: (
        pd.DataFrame
    )  # firm, lean (points above the average firm where that is 50), slope
    sizes: Dict[
        str, float
    ]  # step, lean, noise: what the likelihood chose, on the log-odds


def _logit(good) -> np.ndarray:
    share = np.clip(np.asarray(good, float) / 100, 0.01, 0.99)
    return np.log(share / (1 - share))


def _share(logit) -> np.ndarray:
    return 100 / (1 + np.exp(-np.asarray(logit, float)))


def month_of(date) -> int:
    date = pd.Timestamp(date)
    return 12 * (date.year - 2009) + date.month - 1


def month_name(month: int) -> str:
    return f"{2009 + month // 12}-{month % 12 + 1:02d}"


def levels(ratings: pd.DataFrame) -> Levels:
    """The level of each person in each month, with each firm's lean and slope taken out."""
    from scipy.optimize import minimize

    count = ratings.groupby("firm").size()
    seen = ratings[ratings["firm"].isin(count[count >= MIN_RATINGS].index)]
    firms = sorted(seen["firm"].unique())
    firm = seen["firm"].map(firms.index).to_numpy()
    month = seen["date"].map(month_of).to_numpy()
    who, y = seen["person"].to_numpy(), _logit(seen["good"])
    cells, start = [], {}
    for person in dict.fromkeys(who):
        mine = month[who == person]
        start[person] = len(cells) - mine.min()
        cells += [
            (person, m, m - mine.min()) for m in range(mine.min(), mine.max() + 1)
        ]
    cell = np.array([start[p] + m for p, m in zip(who, month)])
    people, since = np.array([c[0] for c in cells]), np.array([c[2] for c in cells])
    same = (people[:, None] == people[None, :]).astype(float)
    walk = np.minimum(since[:, None], since[None, :]) * same
    centred = np.eye(len(firms)) - 1 / len(firms)

    def spread(x):
        """The levels' prior, each rating's slope, and the ratings' covariance."""
        step, lean, noise = np.exp(x[:3])
        prior = same + step**2 * walk  # the first month: anywhere (sd 1)
        slope = np.exp(x[3:] - x[3:].mean())[firm]
        cov = np.outer(slope, slope) * prior[np.ix_(cell, cell)]
        cov += lean**2 * centred[np.ix_(firm, firm)] + noise**2 * np.eye(len(y))
        return prior, slope, cov

    def unlikely(x) -> float:
        root = np.linalg.cholesky(spread(x)[2])
        z = np.linalg.solve(root, y)
        far = (x[3:] ** 2).sum() / SLOPE_SD**2
        return 0.5 * z @ z + np.log(np.diag(root)).sum() + 0.5 * far

    first = np.r_[np.log([0.12, 0.25, 0.25]), np.zeros(len(firms))]
    x = minimize(unlikely, first, method="L-BFGS-B", options={"maxiter": 60}).x
    prior, slope, cov = spread(x)
    known = np.linalg.inv(cov)
    link = slope[:, None] * prior[cell]
    mean = link.T @ known @ y
    sd = np.sqrt(np.clip(np.diag(prior) - (link * (known @ link)).sum(0), 0, None))
    lean = np.exp(2 * x[1]) * centred[:, firm] @ known @ y
    return Levels(
        months=pd.DataFrame(
            {
                "person": people,
                "month": [c[1] for c in cells],
                "good": _share(mean),
                "lo": _share(mean - MARGIN * sd),
                "hi": _share(mean + MARGIN * sd),
            }
        ),
        firms=pd.DataFrame(
            {"firm": firms, "lean": 25 * lean, "slope": np.exp(x[3:] - x[3:].mean())}
        ),
        sizes=dict(zip(("step", "lean", "noise"), np.exp(x[:3]).round(3).tolist())),
    )


# ----------------------------------------------------------------------------------------
# The file
# ----------------------------------------------------------------------------------------


def _figures(row) -> dict:
    return {key: round(float(getattr(row, key)), 1) for key in ("good", "lo", "hi")}


def office(ratings: pd.DataFrame, terms: Sequence[tuple]) -> dict:
    """Those who held an office, each with a level a month, and the ratings and firms behind them."""
    fitted = levels(ratings)
    counted = ratings[ratings["firm"].isin(fitted.firms["firm"])].sort_values("date")
    holders = []
    for person, party, opened, closed in terms:
        months = fitted.months[fitted.months["person"] == person]
        if months.empty:
            continue
        holders.append(
            {
                "person": person,
                "party": party,
                "start": opened,
                "end": closed,
                "line": [
                    {"month": month_name(int(r.month)), **_figures(r)}
                    for r in months.itertuples()
                ],
            }
        )
    return {
        "holders": holders,
        "ratings": [
            {"date": str(r.date.date()), "firm": r.firm, "good": round(r.good, 1)}
            for r in counted.itertuples()
        ],
        "firms": [
            {"firm": firm, "ratings": int((counted["firm"] == firm).sum())}
            for firm in fitted.firms["firm"]
        ],
    }


def vote_changes() -> List[dict]:
    """For each government since 2009 that has faced a vote: the day, its party, and the party's change
    in points among the model's eight parties."""
    from src.evaluation.backtest import PARTIES, load_truth
    from src.nowcast_context import GOVERNMENTS as VOTED

    _, national, _ = load_truth()
    share = {
        str(day.date()): 100 * votes[list(PARTIES)] / votes[list(PARTIES)].sum()
        for day, votes in national.items()
    }
    return [
        {
            "date": end,
            "party": party,
            "change": round(float(share[end][party] - share[opened][party]), 1),
        }
        for (_, party, opened), (_, _, end) in zip(VOTED[:-1], VOTED[1:])
    ]


def before_votes(governments: dict, changes: Sequence[dict]) -> List[dict]:
    """The government's rating when each election came (its last month with a level, at most three
    months before), beside the change in the vote of its party."""
    out = []
    for vote in changes:
        month = month_of(vote["date"])
        for holder in governments["holders"]:
            if not holder["start"] <= vote["date"] < (holder["end"] or "9999"):
                continue
            known = [
                m
                for m in holder["line"]
                if month - VOTE_WITHIN <= month_of(m["month"] + "-01") <= month
            ]
            if known:
                rating = {key: known[-1][key] for key in ("good", "lo", "hi")}
                out.append({**vote, "person": holder["person"], **rating})
    return out


def leaders_today(ratings: pd.DataFrame, parties: Dict[str, str]) -> List[dict]:
    """Each party leader's level in the last month asked about, and a year before."""
    last = month_of(ratings["date"].max())
    recent = ratings[ratings["date"].map(month_of) > last - LEADERS_SINCE]
    count = recent.groupby("person").size()
    recent = recent[recent["person"].isin(count[count >= MIN_LEADER].index)]
    out = []
    for person, months in levels(recent).months.groupby("person", sort=False):
        now = next(months.iloc[-1:].itertuples())
        if person not in parties or now.month <= last - LEADER_FRESH:
            continue
        before = months.loc[months["month"] == now.month - 12, "good"]
        out.append(
            {
                "person": person,
                "party": parties[person],
                "month": month_name(int(now.month)),
                **_figures(now),
                "before": None if before.empty else round(float(before.iloc[0]), 1),
                "ratings": int(count[person]),
            }
        )
    return sorted(out, key=lambda r: -r["good"])


def build(folder: str) -> dict:
    ratings = read_ratings(folder)
    of = {kind: rows for kind, rows in ratings.groupby("kind")}
    governments = office(of["government"], GOVERNMENTS)
    return {
        "schema": SCHEMA,
        "to": str(ratings["date"].max().date()),
        "governments": governments,
        "votes": before_votes(governments, vote_changes()),
        "presidents": office(of["president"], PRESIDENTS),
        "leaders": leaders_today(of["leader"], LEADERS),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", help="the released ratings, with ratings_long.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    made = build(args.folder)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(made, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
