"""A transfer table before any survey of the new vote exists: election night, or one place.

The links between parties (the table's odds ratios) are taken from a table that is known and fitted to
new totals. Tests, in docs/vote_transfers.md: the links of 2022 to 2024 on the totals of 2025 put about
10% of votes in a different place from the best later estimate, against 19% if nobody switched; over
six pairs of New Zealand elections, whose true tables are published, 2% to 5%. The campaign polls did
not improve it.

    pixi run python -m src.vote_transfers.night --links links.json --projection votes.json --out night.json

`votes.json` holds the projection's draws of the national vote: {"as_of", "previous", "draws": n x 10},
people in each of `CATEGORIES`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from . import CATEGORIES
from .nowcast import SCHEMA, summarise

# How much a link moves (sd of its logarithm). From one election to the next: 0.54 between 2022 to
# 2024 and 2024 to 2025. From the country to one place: 0.35 holds nine in ten of the true tables of
# New Zealand's electorates.
CHANGE_BETWEEN_ELECTIONS = 0.55
CHANGE_BETWEEN_PLACES = 0.35


def fit_totals(links: np.ndarray, rows: np.ndarray, cols: np.ndarray, steps: int = 200) -> np.ndarray:
    """The table with these links and exactly these totals, for one place (K) or many (places x K).
    `links` is one table for all or one per place."""
    one = rows.ndim == 1
    rows, cols = np.atleast_2d(rows).astype(float), np.atleast_2d(cols).astype(float)
    if np.abs(rows.sum(1) - cols.sum(1)).max() > 1e-6 * rows.sum(1).max():
        raise ValueError("the two totals do not count the same people")
    k = np.maximum(np.asarray(links, float), 1e-12)
    per_place = k.ndim == 3
    to_rows, to_cols = ("pkj,pj->pk", "pkj,pk->pj") if per_place else ("kj,pj->pk", "kj,pk->pj")
    v = np.ones(cols.shape)
    for _ in range(steps):
        u = rows / np.maximum(np.einsum(to_rows, k, v), 1e-300)
        v = cols / np.maximum(np.einsum(to_cols, k, u), 1e-300)
    out = u[:, :, None] * k * v[:, None, :]
    return out[0] if one else out


def night_draws(
    links: np.ndarray, rows: np.ndarray, cols: np.ndarray, sd: float = CHANGE_BETWEEN_ELECTIONS, seed: int = 0
) -> np.ndarray:
    """One table per draw of the projection (`cols`, n x K), each with its own change of the links."""
    rng = np.random.default_rng(seed)
    moved = np.asarray(links, float)[None] * np.exp(rng.normal(0, sd, (len(cols),) + np.shape(links)))
    people = cols / cols.sum(1, keepdims=True)
    return fit_totals(moved, np.repeat((rows / rows.sum())[None], len(cols), 0), people)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--links", required=True, help="the last pair's table (pairs.py; estimador-data, private)")
    ap.add_argument("--projection", required=True, help="the night's draws of the national vote")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(args.links, encoding="utf-8") as f:
        links = json.load(f)
    with open(args.projection, encoding="utf-8") as f:
        projection = json.load(f)
    for name, value in (("links", links["categories"]), ("projection", projection["categories"])):
        if list(value) != list(CATEGORIES):
            print(f"TRANSFERS REFUSED: {name} is not over {', '.join(CATEGORIES)}", file=sys.stderr)
            return 2
    drawn = night_draws(
        np.array(links["table"]), np.array(projection["previous"], float), np.array(projection["draws"], float)
    )
    out = {
        "schema": SCHEMA,
        "kind": "vote-transfers-night",
        "run": {"as_of": projection["as_of"], "links": links["pair"], "draws": len(drawn)},
        **summarise(drawn),
    }
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(args.out + ".tmp", args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
