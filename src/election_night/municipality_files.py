"""What the website knows of each municipality besides today's estimate: how it voted since 2009, its
parishes in 2025, who lives there and how that shows in the vote.

    python -m src.election_night.municipality_files --web ../estimador-web

Writes `public/data/elections/municipalities/index.json` (names, addresses, the country's results) and
one file a municipality, named by its address on the site (`viana-do-castelo.json`). They only change
after an election or a census, so nothing here belongs to the daily job; today's estimate is
municipalities.py's.

Shares are of all votes cast, blank and null included, as in the official results. PSD and CDS are
added up as AD in the elections where they stood apart; who came first is read from the lists as they
stood, so the PS won in 2009 although PSD and CDS add up to more.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import unicodedata
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .municipalities import SHOWN_OTHER, other_lists, tenths
from .parishes import (
    _COLUMN,
    _NOT_LISTS,
    CATEGORIES,
    DISTRICTS,
    ELECTIONS,
    INPUTS,
    _lists,
    district_of,
    results,
    traits,
)

FOLDER = "public/data/elections/municipalities"
LAST = max(ELECTIONS)
PROFILE = ["AD", "PS", "CH", "IL", "L", "CDU"]  # the parties compared with the census
ALIKE = 3  # municipalities shown as the most similar
COALITION_BY_REGION = (2015, 2024, 2025)  # PSD and CDS stood together, under two names


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def names(web: str) -> Dict[str, str]:
    """The municipalities' names as the rest of the website writes them."""
    path = sorted(
        glob.glob(os.path.join(web, "public/data/population/v*/places.json"))
    )[-1]
    with open(path, encoding="utf-8") as f:
        return {m[0]: m[1] for m in json.load(f)["municipalities"]}


def addresses(name: Dict[str, str]) -> Dict[str, str]:
    """One slug each; a name used twice takes the island region's name after the mainland's."""
    out, taken = {}, set()
    for code in sorted(name):
        s = slug(name[code])
        if s in taken:
            s += "-" + slug(DISTRICTS[district_of(code)])
        taken.add(s)
        out[code] = s
    return out


def by_municipality(year: int) -> pd.DataFrame:
    d = results(year)[CATEGORIES + ["registered"]]
    return d.groupby(d.index.str[:4]).sum()


def came_first(year: int, digits: int = 4) -> pd.Series:
    """The list with most votes in each municipality (parish, with six digits; "" for the country): one
    of the eight parties, or another list by its own name. Lists are taken as they stood, before PSD
    and CDS are added up."""
    d = _lists(year)
    names = [c for c in d.columns if c not in _NOT_LISTS]
    v = d[names].apply(pd.to_numeric, errors="coerce").fillna(0)
    v = v.groupby(d.index.str[:digits]).sum()
    v.loc[""] = v.sum()
    if (
        year in COALITION_BY_REGION
    ):  # one coalition, under another name in some districts
        kin = [c for c in names if _COLUMN.get(c.upper().replace(" ", "")) == "AD"]
        v.loc["", "AD"] = v.loc["", kin].sum()
    top = v.idxmax(axis=1)
    return top.map(lambda c: _COLUMN.get(c.upper().replace(" ", ""), c))


def like_its_people(folds: int = 5) -> pd.DataFrame:
    """Share of each party in 2025 minus the share its inhabitants would suggest.

    A boosted model learns the vote of a parish from 73 census traits and predicts each district from
    the others, so a municipality is never compared with itself or its neighbours."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    v = results(LAST)
    t = traits().drop(columns=["name", "lat", "lon"]).astype(float).reindex(v.index)
    t["population"] = np.log(t.population)
    cast = v[CATEGORIES].sum(axis=1)
    group = np.array([district_of(c) for c in v.index])
    mun = v.index.str[:4]
    out = {}
    for party in PROFILE:
        share, guess = (v[party] / cast).values, np.zeros(len(v))
        for a, b in GroupKFold(folds).split(t, share, group):
            m = HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=0,
            )
            m.fit(t.values[a], share[a], sample_weight=np.sqrt(cast.values[a]))
            guess[b] = m.predict(t.values[b])
        gap = pd.Series((share - guess) * cast.values, index=v.index)
        out[party] = gap.groupby(mun).sum() / cast.groupby(mun).sum()
    return pd.DataFrame(out)


def alike() -> Dict[str, List[str]]:
    """The municipalities whose inhabitants are most like each one's: nearest in the census traits
    (first ten components, population added), the vote left out."""
    t = traits().drop(columns=["name", "lat", "lon"]).astype(float)
    w = t.pop("population")
    mun = t.index.str[:4]
    people = w.groupby(mun).sum()
    x = t.mul(w, axis=0).groupby(mun).sum().div(people, axis=0)
    x["size"] = np.log(people)
    z = (x - x.mean()) / x.std()
    u, s, _ = np.linalg.svd(z.values, full_matrices=False)
    y = u[:, :10] * s[:10]
    d = ((y[:, None] - y[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    return {
        c: [x.index[j] for j in np.argsort(d[i])[:ALIKE]] for i, c in enumerate(x.index)
    }


def build(web: str) -> Dict[str, dict]:
    name = names(web)
    address = addresses(name)
    past = {y: by_municipality(y) for y in ELECTIONS}
    winner = {y: came_first(y) for y in ELECTIONS}
    adults = pd.read_csv(
        os.path.join(INPUTS, "adult_citizens.csv"), dtype={"code": str}
    ).set_index("code")
    other, gap, near = other_lists(LAST), like_its_people(), alike()
    parish, ahead = results(LAST), came_first(LAST, 6)
    files = {
        "index.json": {
            "schema": 1,
            "base": "all votes cast, blank and null included, without the emigration circles",
            "unit": "tenths of a percentage point",
            "elections": {str(y): d for y, d in ELECTIONS.items()},
            "lists": CATEGORIES,
            "country": {
                str(y): tenths(d[CATEGORIES].sum() / d[CATEGORIES].values.sum())
                for y, d in past.items()
            },
            "first": {str(y): w[""] for y, w in winner.items()},
            "places": [
                [c, name[c], address[c], DISTRICTS[district_of(c)]]
                for c in sorted(name)
            ],
        }
    }
    for c in sorted(name):
        history = {}
        for y, d in past.items():
            v = d.loc[c, CATEGORIES]
            history[str(y)] = {
                "votes": int(v.sum()),
                "roll": int(d.registered[c]),
                "first": winner[y][c],
                "share": tenths(v / v.sum()),
            }
        here = parish[parish.index.str[:4] == c]
        cast = here[CATEGORIES].sum(axis=1)
        now, living = past[LAST].loc[c], float(adults.adults[c])
        out = {
            "schema": 1,
            "code": c,
            "name": name[c],
            "district": DISTRICTS[district_of(c)],
            "history": history,
            "parishes": [
                [
                    i,
                    r["name"],
                    int(cast[i]),
                    tenths(r[CATEGORIES].astype(float) / cast[i]),
                    ahead[i],
                ]
                for i, r in here.loc[cast.sort_values(ascending=False).index].iterrows()
            ],
            "turnout": {
                "roll": round(float(now[CATEGORIES].sum() / now.registered), 3),
                "residents": round(float(now[CATEGORIES].sum() / living), 3),
                "extra": round(float(now.registered / living - 1), 3),
            },
            "alike": [[name[i], address[i]] for i in near[c]],
            "beyond_people": {p: int(round(1000 * gap.loc[c, p])) for p in PROFILE},
        }
        if other.share[c] >= SHOWN_OTHER:
            out["other"] = {
                "name": other["name"][c],
                "share": int(round(1000 * other.share[c])),
            }
        files[f"{address[c]}.json"] = out
    return files


def main(argv: Optional[list] = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--web", required=True, help="an estimador-web checkout")
    a = a.parse_args(argv)
    folder = os.path.join(a.web, FOLDER)
    os.makedirs(folder, exist_ok=True)
    files = build(a.web)
    for file, content in files.items():
        with open(os.path.join(folder, file), "w", encoding="utf-8") as f:
            json.dump(content, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(files)} files in {folder}")


if __name__ == "__main__":
    main()
