"""A transfer table before any survey of the new vote exists: election night, or one place.

The links between parties (the table's odds ratios) are taken from a table that is known and fitted to
new totals. Over six pairs of New Zealand elections, whose true tables are published, this puts 2% to
5% of votes in the wrong place (docs/vote_transfers.md).

    pixi run python -m src.vote_transfers.night --links links.json --projection votes.npz --out night.json

`votes.npz` is what `python -m src.election_night.export_web --draws` writes: `votes` (moments x draws x
lists, national votes with abstention, so a row adds up to the roll), `lists` (their names) and `counted`
(the share of votes counted at each moment). The last moment is used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

from . import ABSTAINED, CATEGORIES, OTHER
from .nowcast import SCHEMA, summarise
from .results import parish_results

# How much a link moves (sd of its logarithm). From one election to the next, set on Portugal's two past
# pairs. From the country to one place, 0.35 holds nine in ten of the true tables of New Zealand's
# electorates.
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


# The projection's lists that this table does not name: other lists, and blank and null votes.
LISTS = {"OTH": OTHER, "BN": OTHER, "ABS": ABSTAINED}


def read_projection(path: str) -> tuple:
    """The last moment's draws over `CATEGORIES` (n x K), and the share of votes counted by then."""
    with np.load(path, allow_pickle=False) as f:
        votes, lists, counted = f["votes"][-1].astype(float), [str(x) for x in f["lists"]], float(f["counted"][-1])
    names = [LISTS.get(x, x) for x in lists]
    if set(names) != set(CATEGORIES):
        raise ValueError(f"the projection's lists are {', '.join(lists)}")
    if votes.shape[1] != len(names) or not np.isfinite(votes).all() or (votes < 0).any():
        raise ValueError("the projection's votes are incomplete")
    draws = np.zeros((len(votes), len(CATEGORIES)))
    for i, name in enumerate(names):
        draws[:, CATEGORIES.index(name)] += votes[:, i]
    return np.maximum(draws, 1.0), counted  # one vote at least: an empty list would lock the fit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--links", required=True, help="the last pair's table (pairs.py; estimador-data, private)")
    ap.add_argument("--projection", required=True, help="the night's draws of the national vote")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(args.links, encoding="utf-8") as f:
        links = json.load(f)
    if list(links["categories"]) != list(CATEGORIES):
        print(f"TRANSFERS REFUSED: the links are not over {', '.join(CATEGORIES)}", file=sys.stderr)
        return 2
    try:
        votes, counted = read_projection(args.projection)
    except (OSError, KeyError, ValueError) as e:
        print(f"TRANSFERS REFUSED: {e}", file=sys.stderr)
        return 2
    previous = links["pair"][1]
    drawn = night_draws(np.array(links["table"]), parish_results(previous).to_numpy().sum(0), votes)
    out = {
        "schema": SCHEMA,
        "kind": "vote-transfers-night",
        "run": {
            "previous": previous,
            "counted": round(counted, 4),
            "draws": len(drawn),
            "made_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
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
