"""The tables between two past elections, for the country and for each mainland município.

The surveys' model gives a first table. Every parish's results then move it: each município gets a table
of its own that fits its parishes, and the sum of those tables and the surveys' settle on one in between.
The published table is halfway between that one and the table of `parish_model`, which fits the surveys
and every parish together with what the census says of each. On New Zealand's true counts, and on polling
houses left out of Portugal's pairs, halfway does better than either (docs/vote_transfers.md).

    pixi run python -m src.vote_transfers.pairs --surveys <folder> --out <folder>

`--surveys` holds surveys_<first>_<second>.json, the surveys of each pair as `Survey` fields. Like
tables.csv they come from unpublished breakdowns, and from the Estudo Eleitoral Português, so they and
what this writes live in estimador-data (private):

    links_<first>_<second>.json   the table, for night.py
    history.json                  each pair beside today's, for nowcast.py --history
    places_<first>_<second>.json  net exchanges in each município
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Tuple

import numpy as np

from . import ABSTAINED, CATEGORIES, PARTIES
from .model import Survey, TransferModel
from .night import CHANGE_BETWEEN_PLACES, fit_totals
from .parish_model import census_of, halfway, parish_table
from .results import parish_pair, parish_results

DRAWS, SEED = 400, 5  # draws of the surveys' model, each taken through the parishes
CHANGES = 3  # changes of the links per draw, so 1,200 tables
PLACE_DRAWS = 400
# How far each round goes from the surveys' table to the parishes'. Between 0.9 and 0.98 the tests
# barely tell the values apart.
PARISH_WEIGHT, ROUNDS = 0.95, 40
# What the draws leave out: with this change of the links (sd of the logarithm) the 90% ranges held
# 96% of New Zealand's true shares; without it, 62%.
LEFT_OUT = 0.2
SHOWN = ("AD", "PS", "CH", ABSTAINED)


def read_surveys(path: str) -> List[Survey]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return [
        Survey(r["name"], r["house"], *(np.array(r[k], float) for k in ("counts", "groups", "answers")), r["by"])
        for r in rows
    ]


def with_parishes(table: np.ndarray, town: np.ndarray, earlier: np.ndarray, later: np.ndarray) -> np.ndarray:
    """The surveys' `table` moved by the parishes (`earlier` and `later`, parishes x K people; `town`
    numbers each one's município). Shares of the roll, on the parishes' totals."""
    k = table.shape[0]
    rows, cols = earlier.sum(0), later.sum(0)
    surveys = fit_totals(table, rows, cols)
    links = np.repeat((surveys / surveys.sum(1, keepdims=True))[None], town.max() + 1, 0)
    for _ in range(ROUNDS):
        towns = np.zeros(links.shape)
        np.add.at(towns, town, fit_totals(links[town], earlier, later, steps=8))
        country = towns.sum(0)
        middle = fit_totals(country**PARISH_WEIGHT * (surveys + 1e-3) ** (1 - PARISH_WEIGHT), rows, cols, steps=60)
        links = towns * (middle / np.maximum(country, 1e-9)) + 1e-6
        links /= links.sum(2, keepdims=True)
    return fit_totals(links[town], earlier, later, steps=40).sum(0) / rows.sum()


def fit_pair(surveys: List[Survey], first: int, second: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """The table, its draws (shares of the roll) and the roll, on the mainland's official totals."""
    rows, cols = parish_results(first, True).sum().to_numpy(), parish_results(second, True).sum().to_numpy()
    roll, cols = rows.sum(), cols * rows.sum() / cols.sum()
    model = TransferModel(surveys, rows, cols, len(CATEGORIES) - 1).fit()
    codes, earlier, later = parish_pair(first, second)
    town = np.unique([c[:4] for c in codes], return_inverse=True)[1]
    settled = with_parishes(model.table, town, earlier, later)
    together = parish_table(surveys, town, earlier, later, census_of(codes), len(CATEGORIES) - 1)
    middle = halfway(settled, together, earlier.sum(0), later.sum(0))
    table = fit_totals(middle, rows, cols) / roll
    # The parishes' model has no draws of its own: every draw moves as the table does.
    draws = np.stack([with_parishes(t, town, earlier, later) for t in model.draws(DRAWS, seed=SEED)])
    draws *= middle / settled
    draws = np.repeat(draws, CHANGES, 0)
    draws *= np.exp(np.random.default_rng(SEED + 1).normal(0, LEFT_OUT, draws.shape))
    people = (np.repeat(m[None], len(draws), 0) for m in (rows, cols))
    return table, fit_totals(draws, *people) / roll, float(roll)


def again(tables: np.ndarray) -> Dict[str, Dict[str, list]]:
    """Of 100 of a party's voters who voted again: means and 90% ranges."""
    voted = tables[:, :-1, :-1]
    share = 100 * voted / voted.sum(2, keepdims=True)
    q = np.stack([share.mean(0), *np.percentile(share, [5, 95], axis=0)]).round(1)
    names = CATEGORIES[:-1]
    return {a: {b: q[:, i, j].tolist() for j, b in enumerate(names)} for i, a in enumerate(names)}


def net(tables: np.ndarray, scale: float = 1.0) -> List[dict]:
    """Votes that changed hands between the shown groups, net, loser first."""
    at = {p: CATEGORIES.index(p) for p in SHOWN}
    out = []
    for i, a in enumerate(SHOWN):
        for b in SHOWN[i + 1 :]:
            flow = scale * (tables[:, at[a], at[b]] - tables[:, at[b], at[a]])
            loser, winner = (a, b) if flow.mean() >= 0 else (b, a)
            flow = flow if loser == a else -flow
            votes = (flow.mean(), *np.percentile(flow, [5, 95]))
            out.append({"from": loser, "to": winner, "votes": [int(round(v)) for v in votes]})
    return sorted(out, key=lambda r: -r["votes"][0])


def by_municipio(draws: np.ndarray, first: int, second: int) -> Dict[str, list]:
    """The national links fitted to every parish's totals and added up by município. The margins
    carry the doubt in the links and how far one place may differ from the country."""
    codes, a, b = parish_pair(first, second)
    towns, where = np.unique([c[:4] for c in codes], return_inverse=True)
    rng = np.random.default_rng(SEED + 2)
    pick = rng.integers(0, len(draws), PLACE_DRAWS)
    k = len(CATEGORIES)
    out = np.empty((PLACE_DRAWS, len(towns), k, k))
    for d, i in enumerate(pick):
        local = np.exp(rng.normal(0, CHANGE_BETWEEN_PLACES, (len(towns), k, k)))[where]
        tables = fit_totals(draws[i][None] * local, a, b, steps=30)
        out[d] = 0
        np.add.at(out[d], where, tables)
    return {str(t): net(out[:, i]) for i, t in enumerate(towns)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--surveys", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    def save(name, value):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")
        print("wrote", os.path.join(args.out, name))

    found = sorted(re.findall(r"^surveys_(\d{4})_(\d{4})\.json$", "\n".join(os.listdir(args.surveys)), re.M))
    if not found:
        print("TRANSFERS REFUSED: no surveys_<first>_<second>.json", file=sys.stderr)
        return 2
    history = []
    for first, second in ((int(a), int(b)) for a, b in found):
        table, draws, roll = fit_pair(
            read_surveys(os.path.join(args.surveys, f"surveys_{first}_{second}.json")), first, second
        )
        save(
            f"links_{first}_{second}.json",
            {"pair": [first, second], "categories": CATEGORIES, "table": table.tolist()},
        )
        kept = again(draws)
        history.append({"from": first, "to": second, "again": {p: kept[p] for p in PARTIES}, "net": net(draws, roll)})
        latest = (draws, first, second)
    save("history.json", history)
    first, second = latest[1:]
    save(
        f"places_{first}_{second}.json",
        {"schema": 1, "kind": "vote-transfers-places", "from": first, "to": second, "places": by_municipio(*latest)},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
