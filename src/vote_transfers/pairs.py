"""The tables between two past elections, for the country and for each mainland município.

The surveys give one table on the official totals, as for today (model.py). Its links, fitted to each
parish's two results and added up, give the exchanges in every município.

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
from .results import parish_pair, parish_results

DRAWS, PLACE_DRAWS, SEED = 1000, 400, 7
# What the draws leave out (sd of a link's logarithm). The British test scored the national ranges with it: they held
# the truth 92% of the time. The municípios' ranges have CHANGE_BETWEEN_PLACES instead, as in their own test.
LEFT_OUT = 0.2
SHOWN = ("AD", "PS", "CH", ABSTAINED)


def read_surveys(path: str) -> List[Survey]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return [
        Survey(r["name"], r["house"], *(np.array(r[k], float) for k in ("counts", "groups", "answers")), r["by"])
        for r in rows
    ]


def on_totals(tables: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The draws on the official totals, as shares of the roll."""
    people = (np.repeat(m[None], len(tables), 0) for m in (rows, cols))
    return fit_totals(tables, *people) / rows.sum()


def fit_pair(surveys: List[Survey], first: int, second: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """On the mainland's official totals: the table, the draws of the national figures and those the municípios
    start from (shares of the roll), and the roll."""
    rows, cols = (parish_results(year, True).to_numpy().sum(0) for year in (first, second))
    roll, cols = rows.sum(), cols * rows.sum() / cols.sum()
    model = TransferModel(surveys, rows, cols, CATEGORIES.index(ABSTAINED)).fit()
    links = model.draws(DRAWS, seed=SEED)
    left_out = np.exp(np.random.default_rng(SEED + 1).normal(0, LEFT_OUT, links.shape))
    table = fit_totals(model.table, rows, cols) / roll
    return table, on_totals(links * left_out, rows, cols), on_totals(links, rows, cols), float(roll)


def around(middle: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """The figure and its 90% range: the figure is the tested table's, the range is the draws'."""
    return np.stack([middle, *np.percentile(draws, [5, 95], axis=0)])


def again(table: np.ndarray, draws: np.ndarray) -> Dict[str, Dict[str, list]]:
    """Of 100 of a party's voters who voted again: figures and 90% ranges."""

    def share(tables):
        voted = tables[..., :-1, :-1]
        return 100 * voted / voted.sum(-1, keepdims=True)

    q = around(share(table), share(draws)).round(1)
    names = CATEGORIES[:-1]
    return {a: {b: q[:, i, j].tolist() for j, b in enumerate(names)} for i, a in enumerate(names)}


def came(table: np.ndarray, draws: np.ndarray) -> Dict[str, Dict[str, list]]:
    """Of 100 of a party's voters at the second election, what they had done at the first: figures and 90% ranges."""

    def share(tables):
        voted = tables[..., :, :-1]
        return 100 * voted / voted.sum(-2, keepdims=True)

    q = around(share(table), share(draws)).round(1)
    return {b: {a: q[:, i, j].tolist() for i, a in enumerate(CATEGORIES)} for j, b in enumerate(CATEGORIES[:-1])}


def net(table: np.ndarray, draws: np.ndarray, scale: float = 1.0) -> List[dict]:
    """Votes that changed hands between the shown groups, net, loser first."""
    at = {p: CATEGORIES.index(p) for p in SHOWN}
    out = []
    for i, a in enumerate(SHOWN):
        for b in SHOWN[i + 1 :]:
            middle, flow = (scale * (t[..., at[a], at[b]] - t[..., at[b], at[a]]) for t in (table, draws))
            loser, winner, sign = (a, b, 1) if middle >= 0 else (b, a, -1)
            votes = around(sign * middle, sign * flow)
            out.append({"from": loser, "to": winner, "votes": [int(round(v)) for v in votes]})
    return sorted(out, key=lambda r: -r["votes"][0])


def by_municipio(table: np.ndarray, draws: np.ndarray, first: int, second: int) -> Dict[str, list]:
    """The national links fitted to every parish's totals and added up by município. The margins
    carry the doubt in the links and how far one place may differ from the country."""
    codes, earlier, later = parish_pair(first, second)
    towns, where = np.unique([c[:4] for c in codes], return_inverse=True)
    k, rng = len(CATEGORIES), np.random.default_rng(SEED)

    def settled(links):
        out = np.zeros((len(towns), k, k))
        np.add.at(out, where, fit_totals(links, earlier, later, steps=30))
        return out

    drawn = np.stack(
        [
            settled(draws[i] * np.exp(rng.normal(0, CHANGE_BETWEEN_PLACES, (len(towns), k, k)))[where])
            for i in rng.integers(0, len(draws), PLACE_DRAWS)
        ]
    )
    return {str(t): net(middle, drawn[:, i]) for i, (t, middle) in enumerate(zip(towns, settled(table)))}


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
        table, draws, links, roll = fit_pair(
            read_surveys(os.path.join(args.surveys, f"surveys_{first}_{second}.json")), first, second
        )
        save(
            f"links_{first}_{second}.json",
            {"pair": [first, second], "categories": CATEGORIES, "table": table.tolist()},
        )
        kept, origins = again(table, draws), came(table, draws)
        history.append(
            {
                "from": first,
                "to": second,
                "again": {p: kept[p] for p in PARTIES},
                "came": {p: origins[p] for p in PARTIES},
                "net": net(table, draws, roll),
            }
        )
    save("history.json", history)
    places = by_municipio(table, links, first, second)  # the last pair's
    save(
        f"places_{first}_{second}.json",
        {"schema": 1, "kind": "vote-transfers-places", "from": first, "to": second, "places": places},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
