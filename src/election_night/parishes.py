"""Parish results of seven legislative elections on one set of parties, and what was known of each
parish before the vote.

Shares are of all votes cast, blank and null included, as the official results give them.

Parishes were merged in 2013. For the elections of 2009 and 2011 the old parishes are added up into
the new ones, matched by name within each municipality; what cannot be matched is pooled, with the
new parishes left over in the same municipality, so no vote is lost.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
INPUTS = os.path.join(DATA, "election_night")

PARTIES = ["AD", "PS", "CH", "IL", "L", "CDU", "BE", "PAN"]
CATEGORIES = PARTIES + ["OTH", "BN"]  # other lists; blank and null votes
K = len(CATEGORIES)

ELECTIONS = {
    2009: "2009-09-27",
    2011: "2011-06-05",
    2015: "2015-10-04",
    2019: "2019-10-06",
    2022: "2022-01-30",
    2024: "2024-03-10",
    2025: "2025-05-18",
}
PAIRS = [
    (2009, 2011),
    (2011, 2015),
    (2015, 2019),
    (2019, 2022),
    (2022, 2024),
    (2024, 2025),
]

UPCOMING = 9999  # the next legislative election, whenever it is

# European and presidential elections held after the first legislative election of the pair
BETWEEN = {
    2015: ["europeias_2014"],
    2019: ["europeias_2019"],
    2022: ["presidenciais_2021"],
    2025: ["europeias_2024"],
    UPCOMING: ["presidenciais_2026"],
}
# From a presidential election only Chega's vote is used, since its leader was the candidate. In 2021
# he drew the map of 2022 (it explains 56% of the party's local surprises); the candidates backed by
# Iniciativa Liberal, CDU and Bloco that year said nothing about it.
OWN_CANDIDATE = {"presidenciais_2021": ["CH"], "presidenciais_2026": ["CH"]}
BETWEEN_DATES = {
    "europeias_2014": "2014-05-25",
    "europeias_2019": "2019-05-26",
    "presidenciais_2021": "2021-01-24",
    "europeias_2024": "2024-06-09",
    "presidenciais_2026": "2026-01-18",
}

DISTRICTS = {
    "01": "Aveiro", "02": "Beja", "03": "Braga", "04": "Bragança", "05": "Castelo Branco", "06": "Coimbra",
    "07": "Évora", "08": "Faro", "09": "Guarda", "10": "Leiria", "11": "Lisboa", "12": "Portalegre",
    "13": "Porto", "14": "Santarém", "15": "Setúbal", "16": "Viana do Castelo", "17": "Vila Real",
    "18": "Viseu", "30": "Madeira", "40": "Açores",
}  # fmt: skip

_COLUMN = {
    "PS": "PS",
    "CH": "CH",
    "CHEGA": "CH",
    "PPD/PSD": "AD",
    "CDS-PP": "AD",
    "PPD/PSD.CDS-PP": "AD",
    "PPD/PSD.CDS-PP.PPM": "AD",
    "CDS-PP.PPM": "AD",
    "IL": "IL",
    "L": "L",
    "L/TDA": "L",
    "PCP-PEV": "CDU",
    "B.E.": "BE",
    "BE": "BE",
    "PAN": "PAN",
}
_NOT_LISTS = {
    "code",
    "name",
    "number_voters",
    "percentage_voters",
    "subscribed_voters",
    "null_votes",
    "blank_votes",
}


def column_of(ballot: str) -> Optional[str]:
    """The party that a list on the ballot stands for here; None for one of the other lists."""
    return _COLUMN.get(ballot.upper().replace(" ", ""))


def district_of(code: str) -> str:
    """Two-digit constituency of a parish or municipality code (Madeira 30, Azores 40)."""
    c = str(code)[:2]
    return "30" if c in ("31", "32") else "40" if c >= "41" else c


def _lists(year: int) -> pd.DataFrame:
    """The official file, indexed by parish code, one column a list."""
    d = pd.read_parquet(os.path.join(DATA, f"legislativas_{year}.parquet"))
    d = d.rename(
        columns={
            "territoryCode": "code",
            "territory_code": "code",
            "territoryName": "name",
            "territory_name": "name",
        }
    )
    d["code"] = d.code.str.replace("LOCAL-", "")
    d = d[
        (d.subscribed_voters > 0) & ~d.code.str[:2].isin(["80", "90", "99"])
    ]  # no emigration circles
    return d.set_index("code")


@lru_cache(maxsize=None)
def results(year: int) -> pd.DataFrame:
    """Votes by parish for each category, the roll (`registered`) and the parish's name."""
    d = _lists(year)
    out = pd.DataFrame(0.0, index=d.index, columns=CATEGORIES)
    for c in d.columns:
        if c not in _NOT_LISTS:
            out[column_of(c) or "OTH"] += pd.to_numeric(d[c], errors="coerce").fillna(0)
    out["BN"] = d.null_votes.fillna(0) + d.blank_votes.fillna(0)
    out["registered"] = d.subscribed_voters.astype(float)
    out["name"] = d.name
    return out


@lru_cache(maxsize=None)
def largest_other(year: int) -> Dict[str, float]:
    """Share of the 'other lists' votes held by the largest of them, by constituency.

    Only one of the lists that make up 'other' can be near a seat (JPP in Madeira), and this is the
    part of the total it competes with."""
    d = _lists(year)
    others = [c for c in d.columns if c not in _NOT_LISTS and column_of(c) is None]
    v = (
        d[others]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .groupby(d.index.map(district_of))
        .sum()
    )
    return (v.max(axis=1) / v.sum(axis=1).clip(lower=1)).to_dict()


@lru_cache(maxsize=None)
def cds_apart(year: int) -> pd.Series:
    """Votes by parish of a CDS list that stood apart from PSD's (2009, 2011, 2019, most of 2022).

    Everywhere in this package the two are added up as AD, as they have stood since 2024. Seats are
    another matter: D'Hondt gives two lists fewer than it gives their sum."""
    d = _lists(year)
    own = d[[c for c in d.columns if c.upper().startswith("CDS")]]
    return own.apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype(float)


def cds_before(year: int) -> Dict[str, float]:
    """The part of AD's votes that a CDS list of its own had, by constituency, the last time before
    `year` that it stood there."""
    out = {}
    for y in [y for y in ELECTIONS if y < year]:
        by_district = lambda v: v.groupby(v.index.map(district_of)).sum()
        own = by_district(cds_apart(y))
        out.update((own / by_district(results(y).AD))[own > 0].to_dict())
    return out


# --- the merger of 2013 ------------------------------------------------------------------------


def _plain(s: str) -> str:
    s = (
        unicodedata.normalize("NFKD", str(s).replace("S.", "S "))
        .encode("ascii", "ignore")
        .decode()
        .lower()
    )
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ,]+", " ", s)).strip()


def _short(s: str) -> str:
    """Name without the words in brackets and without 'União das Freguesias de'."""
    s = re.sub(
        r"\(.*?\)",
        " ",
        unicodedata.normalize("NFKD", str(s))
        .encode("ascii", "ignore")
        .decode()
        .lower(),
    )
    s = re.sub(r"[^a-z0-9 ,]+", " ", s)
    s = re.sub(r"\buniao d(?:e|as) freguesias(?: d(?:e|o|a))?\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _bracket(s: str) -> str:
    m = re.search(r"\((.*?)\)", str(s))
    return _plain(m.group(1)) if m else ""


def _word(needle: str, text: str) -> bool:
    return re.search(r"(^|[ ,])" + re.escape(needle) + r"($|[ ,])", text) is not None


def _match(name: str, new: List[Tuple[str, str, str]]) -> List[str]:
    """New parishes (code, short name, full name) that an old parish's name may belong to."""
    short, inside = _short(name), _bracket(name)
    if inside:
        first = short.split()[0] if short else ""
        both = [
            c
            for c, _, full in new
            if _word(inside, full) and (not first or first in full)
        ]
        return both or [c for c, _, full in new if _word(inside, full)]
    whole = [
        c
        for c, s, _ in new
        if short in [p.strip() for p in re.split(r",| e ", s) if p.strip()]
    ]
    return whole or [c for c, s, _ in new if _word(short, s)]


@lru_cache(maxsize=None)
def crosswalk() -> Tuple[pd.Series, pd.Series]:
    """(old parish -> unit, new parish -> unit). A unit is a parish of the new map or, where the old
    ones do not add up, a pool ('P' + municipality)."""
    old, new = results(2011), results(2015)
    home = {c: c for c in old.index.intersection(new.index)}
    fresh = new.loc[new.index.difference(old.index)]
    gone = old.loc[old.index.difference(new.index)]
    for mun, group in gone.groupby(gone.index.str[:4]):
        there = [
            (c, _short(n), _plain(n))
            for c, n in fresh.name[fresh.index.str[:4] == mun].items()
        ]
        for code, name in group.name.items():
            hit = _match(name, there)
            if len(hit) == 1:
                home[code] = hit[0]
    roll = old.registered.groupby(pd.Series(home).reindex(old.index)).sum()
    ratio = roll.reindex(new.index) / new.registered
    off = new.index[ratio.isna() | (ratio < 0.8) | (ratio > 1.3)]
    unit = {c: ("P" + c[:4] if c in set(off) else c) for c in new.index}
    units = set(unit.values())
    before = {}
    for c in old.index:
        u = unit[home[c]] if c in home else "P" + c[:4]
        if (
            u not in units
        ):  # a pool with no new parish joins the municipality's largest one
            u = unit[new.registered[new.index.str[:4] == c[:4]].idxmax()]
        before[c] = u
    reached = set(before.values())
    for c, u in unit.items():  # and one with no old parish joins the largest that has
        if u not in reached:
            near = [
                x for x in new.index[new.index.str[:4] == c[:4]] if unit[x] in reached
            ]
            unit[c] = unit[new.registered[near].idxmax()]
    return pd.Series(before), pd.Series(unit)


# --- a pair of elections -----------------------------------------------------------------------


@lru_cache(maxsize=None)
def traits() -> pd.DataFrame:
    return pd.read_parquet(os.path.join(INPUTS, "parish_traits.parquet")).set_index(
        "code"
    )


@lru_cache(maxsize=None)
def between(election: str) -> pd.DataFrame:
    """Votes of a European or presidential election by parish, or by municipality (four-digit codes)
    where that is all there is; parties that did not stand are missing."""
    d = pd.read_parquet(os.path.join(INPUTS, "between_elections.parquet"))
    d = (
        d[d.election == election]
        .set_index("code")
        .drop(columns="election")
        .astype(float)
    )
    ran = [p for p in OWN_CANDIDATE.get(election, PARTIES) if d[p].sum() > 0]
    return d[ran + ["votes"]]


@dataclass
class Transition:
    """Two consecutive legislative elections on the parishes they share.

    `votes1` and `registered1` are the results of the second one: the projection may read them only
    for the parishes counted so far (and `registered1`, the roll, which is known before the vote).
    """

    first: int
    second: int
    codes: pd.Index
    votes0: np.ndarray
    registered0: np.ndarray
    votes1: np.ndarray
    registered1: np.ndarray
    cds1: np.ndarray  # of AD's votes1, those of a CDS list of its own
    traits: pd.DataFrame
    place: np.ndarray  # km north, km east
    municipality: np.ndarray
    district: np.ndarray

    def __len__(self) -> int:
        return len(self.codes)

    def take(self, which: np.ndarray) -> "Transition":
        """The same for some of the parishes (a mask)."""
        cut = {f.name: getattr(self, f.name) for f in fields(self)}
        return Transition(
            **{k: v if k in ("first", "second") else v[which] for k, v in cut.items()}
        )


def transition(first: int, second: int) -> Transition:
    before, after = (
        results(first)[CATEGORIES + ["registered"]],
        results(second)[CATEGORIES + ["registered"]].assign(cds=cds_apart(second)),
    )
    t = traits()
    numbers = t.drop(columns=["name", "population"]).astype(float)
    if second <= 2015:
        old, new = crosswalk()
        before = before.groupby(old.reindex(before.index)).sum()
        after = after.groupby(
            (old if second == 2011 else new).reindex(after.index)
        ).sum()
        weight = t.population.reindex(new.index).fillna(1).astype(float)
        numbers = numbers.reindex(new.index).mul(weight, axis=0).groupby(new).sum()
        numbers = numbers.div(weight.groupby(new).sum(), axis=0)
    ix = before.index.intersection(after.index).intersection(numbers.index)
    before, after = before.loc[ix], after.loc[ix]
    voted = (before[CATEGORIES].sum(axis=1) > 0) & (after[CATEGORIES].sum(axis=1) > 0)
    before, after, numbers = before[voted], after[voted], numbers.loc[ix][voted]
    mun = np.array(
        [c[1:5] if c.startswith("P") else c[:4] for c in before.index], dtype="U4"
    )
    return Transition(
        first=first,
        second=second,
        codes=before.index,
        votes0=before[CATEGORIES].values,
        registered0=before.registered.values,
        votes1=after[CATEGORIES].values,
        registered1=after.registered.values,
        cds1=after.cds.values,
        traits=numbers.drop(columns=["lat", "lon"]),
        place=numbers[["lat", "lon"]].values * np.array([111.0, 85.0]),
        municipality=mun,
        district=np.array([district_of(m) for m in mun], dtype="U2"),
    )


def upcoming() -> Transition:
    """The last election and the next one, before any vote: `votes1` repeats the last result and
    must not be read, the roll is the last one."""
    last = max(ELECTIONS)
    now = results(last)
    numbers = traits().drop(columns=["name", "population"]).astype(float)
    ix = now.index.intersection(numbers.index)
    votes, roll = now.loc[ix, CATEGORIES].values, now.registered.loc[ix].values
    mun = np.array([c[:4] for c in ix], dtype="U4")
    numbers = numbers.loc[ix]
    return Transition(
        first=last,
        second=UPCOMING,
        codes=ix,
        votes0=votes,
        registered0=roll,
        votes1=votes.copy(),
        registered1=roll.copy(),
        cds1=np.zeros(len(ix)),
        traits=numbers.drop(columns=["lat", "lon"]),
        place=numbers[["lat", "lon"]].values * np.array([111.0, 85.0]),
        municipality=mun,
        district=np.array([district_of(m) for m in mun], dtype="U2"),
    )
