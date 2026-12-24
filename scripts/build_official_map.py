"""Write data/election_night/parishes_2026.csv: which of this model's parishes each one on the official
results site belongs to, and what the January 2026 presidential vote gave Ventura there.

    collect-data election-night https://www.eleicoes.mai.gov.pt/presidenciais2026_1S --name presidenciais2026_1S
    python scripts/build_official_map.py --state ~/code/estimador-data/data/election_night/presidenciais2026_1S/state.json

(The first line is estimador-data's and takes a few minutes.) The site gives names and no codes. Its
map since 2025 has 3,259 parishes, because 134 of this model's 3,092 were split again; every one of
ours is one of them or the sum of a few. A parish is matched inside its municipality: by
the same name, else by the union whose name holds its own, else by the closest name, else by hand. The
number of voters then checks the match: a union's parts must add up to the roll it had in May 2025.

It also raises the presidential vote in between_elections.parquet from the municipality to the parish.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import unicodedata

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.election_night.live import OFFICIAL_MAP, names_of  # noqa: E402
from src.election_night.parishes import ELECTIONS, INPUTS  # noqa: E402

PLACE = ["district", "municipality", "parish"]
# Parishes whose name is nowhere in that of the union they left, found by the voters missing from it.
BY_HAND = {
    ("Odemira", "Bicos"): "021122",  # Vale de Santiago
    ("Figueira da Foz", "Brenha"): "060519",  # Alhadas
    ("Figueira da Foz", "Santana"): "060521",  # Ferreira-a-Nova
    ("Paços de Ferreira", "Modelos"): "130918",  # Paços de Ferreira
}
OFF = 0.10  # how far a parish's roll may be from May 2025's, plus the voters below
OFF_VOTERS = 60


def plain(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    for short, whole in (("s", "sao"), ("sta", "santa"), ("sto", "santo")):
        s = re.sub(rf"\b{short}\.\s*", f"{whole} ", s)
    s = re.sub(r"\buniao das freguesias (de|da|do|das|dos)?\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def likeness(name: str, union: str) -> float:
    """2 and more when the union's name holds the parish's own, whole; below that, the words shared."""
    words = set(name.split()) - {"de", "da", "do", "das", "dos", "e"}
    shared = len(words & set(union.split())) / max(1, len(words))
    alike = difflib.SequenceMatcher(None, name, union).ratio() / 10
    return 2 * (f" {name} " in f" {union} ") + shared + alike


def match(official: pd.DataFrame, ours: pd.DataFrame) -> pd.DataFrame:
    """The official parishes with the code of ours that each belongs to."""
    code = {}
    here = ours.assign(name=ours.parish.map(plain)).groupby(PLACE[:2])
    for place, rows in official.groupby(PLACE[:2]):
        left = dict(zip(here.get_group(place).name, here.get_group(place).code))
        rest = []
        for name in rows.parish:
            if plain(name) in left:
                code[(*place, name)] = left.pop(plain(name))
            else:
                rest.append(name)
        for name in rest:
            code[(*place, name)] = (
                BY_HAND.get((place[1], name))
                or max(left.items(), key=lambda x: (likeness(plain(name), x[0]), x[1]))[
                    1
                ]
            )
    return official.assign(code=[code[tuple(r)] for r in official[PLACE].values])


def check(matched: pd.DataFrame, ours: pd.DataFrame) -> None:
    now = matched.groupby("code").roll.sum()
    if missing := sorted(set(ours.code) - set(now.index)):
        raise SystemExit(f"no official parish for {missing}")
    before = ours.set_index("code").roll.reindex(now.index)
    off = (now - before).abs() > OFF * before + OFF_VOTERS
    split = matched.code.duplicated(keep=False)
    print(
        f"{len(matched)} official parishes for {len(before)} of ours; {matched.code[split].nunique()} of "
        f"these are now {split.sum()}. Rolls off by more than {OFF:.0%} and {OFF_VOTERS} voters: {off.sum()}"
    )
    if off.any():
        raise SystemExit(pd.DataFrame({"now": now, "before": before})[off].to_string())


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--state", required=True, help="state.json of that election")
    a = a.parse_args()
    with open(a.state, encoding="utf-8") as f:
        state = json.load(f)
    rows = state["parishes"]
    if len(rows) != state["parishes_total"]:
        raise SystemExit("that count is not complete")
    ours = names_of(max(ELECTIONS))
    matched = match(pd.DataFrame(rows)[[*PLACE, "roll"]], ours)
    check(matched, ours)
    matched[[*PLACE, "code", "roll"]].sort_values(["code", "parish"]).to_csv(
        OFFICIAL_MAP, index=False
    )

    candidate = next(c for c in rows[0]["votes"] if plain(c).endswith("ventura"))
    vote = pd.DataFrame(
        {
            "code": matched.code,
            "CH": [r["votes"].get(candidate, 0) for r in rows],
            "votes": [r["voters"] for r in rows],
        }
    )
    vote = vote.groupby("code").sum().reset_index()
    path = os.path.join(INPUTS, "between_elections.parquet")
    d = pd.read_parquet(path)
    vote["election"] = "presidenciais_2026"
    new = pd.concat(
        [
            d[d.election != "presidenciais_2026"],
            vote.astype({"CH": "float32", "votes": "float32"}),
        ]
    )
    new[d.columns].reset_index(drop=True).to_parquet(
        path, compression="zstd", index=False
    )
    print(f"{candidate}: {vote.CH.sum():,.0f} of {vote.votes.sum():,.0f} votes")


if __name__ == "__main__":
    main()
