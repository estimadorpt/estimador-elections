"""Were the seats the estimate calls safe won, and how many did it put in the wrong district?

The Círculos page of estimador.pt says which seats are safe (one party wins them in 95 of 100
possible results, the low end of its 90% margin) and puts every seat in a district so that the
districts add up to the national estimate. Both rest on one figure the export writes: how often a
party elects at least one, two, three... deputies in a circle. This checks them on the five elections
since 2015, 7, 28 and 56 days out, with the district step of the live estimate
(`district_posterior_from_national`) and national shares from the quick model
(`district_protocol.quick_national`). The result is in `docs/district_seats_2026-12-25.md`.

    python -m src.evaluation.district_seats RUN [--national-dir DIR]

RUN is the folder of an accepted nowcast, which lends the quick model its variances.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from collections import Counter
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import Bounds, LinearConstraint, milp

from src.evaluation import district_protocol as protocol
from src.evaluation.backtest import PARTIES, load_truth, seats_for
from src.processing.district_swing import (
    district_posterior_from_national,
    seats_from_district_shares,
)
from src.processing.in_between import held
from src.processing.polling_error import add_polling_error

SAFE = 0.95
BANDS = [0, 1 - SAFE, 0.2, 0.35, 0.5, 0.65, 0.8, SAFE, 1.0001]


def chances(won: np.ndarray) -> np.ndarray:
    """Seats (draws, districts, parties) to how often each party elects its 1st, 2nd... deputy there."""
    return (won[..., None] > np.arange(won.max())).mean(0)


def round_to(mean: np.ndarray, total: int) -> np.ndarray:
    """Mean seats as whole numbers that add up to `total`, by largest remainder, as the site prints them."""
    seats = np.floor(mean).astype(int)
    seats[np.argsort(-(mean - seats))[: total - seats.sum()]] += 1
    return seats


def place(
    chance: np.ndarray, sizes: Sequence[int], totals: Optional[Sequence[int]] = None
) -> np.ndarray:
    """The seats of each party in each district with the highest sum of chances that fill every district
    and, with `totals`, give every party its national number. The site does the same in TypeScript
    (estimador-web `src/lib/nowcast-seats.ts`)."""
    districts, parties, _ = chance.shape
    cells = np.argwhere(chance > 0)
    rows = [cells[:, 0] == d for d in range(districts)]
    bounds = list(sizes)
    if totals is not None:
        rows += [cells[:, 1] == j for j in range(parties)]
        bounds += list(totals)
    best = milp(
        -chance[tuple(cells.T)],
        constraints=LinearConstraint(np.array(rows, float), bounds, bounds),
        integrality=np.ones(len(cells)),
        bounds=Bounds(0, 1),
    )
    out = np.zeros((districts, parties), int)
    np.add.at(out, (cells[:, 0], cells[:, 1]), best.x.round().astype(int))
    return out


def misplaced(seats: np.ndarray, truth: np.ndarray) -> int:
    """Seats that went to another party than the one that won them, district by district."""
    return int(np.abs(seats - truth).sum() // 2)


def replay(national_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Every chance with whether the seat was won, and the seats misplaced by each way of naming them."""
    district, national, sizes = load_truth()
    cells, rows = [], []
    for i, target in enumerate(protocol.STAGE_B_TARGETS):
        day = pd.Timestamp(target)
        last = max(t for t in national if t < day)
        seats = seats_for(target, sizes.index)

        def elected(shares: np.ndarray) -> np.ndarray:
            return seats_from_district_shares(shares[None], seats)[0]

        truth, before = elected(district[day].values), elected(district[last].values)
        for days in protocol.HORIZONS:
            path = f"{national_dir}/quick__{target}__h{days:03d}__national.npy"
            draws = add_polling_error(
                np.load(path),
                protocol.POLLING_TAU[days],
                np.random.default_rng(100 * i + days),
            )
            shares = district_posterior_from_national(
                xr.DataArray(
                    draws[None],
                    dims=("chain", "draw", "parties_complete"),
                    coords={
                        "chain": [0],
                        "draw": np.arange(len(draws)),
                        "parties_complete": PARTIES,
                    },
                ),
                day,
                seed=7 + 100 * i + days,
                in_between=held(last, day - pd.Timedelta(days=days)),
            )
            won = seats_from_district_shares(shares.values[0], seats)
            chance = chances(won)
            for d, j, k in np.argwhere(chance > 0):
                cells.append((target, days, chance[d, j, k], truth[d, j] > k))
            usual = [
                Counter(map(tuple, won[:, d])).most_common(1)[0][0]
                for d in range(len(seats))
            ]
            totals = round_to(won.mean(0).sum(0), int(np.sum(seats)))
            rows.append(
                {
                    "election": target,
                    "days": days,
                    "as last time": misplaced(before, truth),
                    "most frequent result": misplaced(np.array(usual), truth),
                    "likeliest seats": misplaced(place(chance, seats), truth),
                    "adding up": misplaced(place(chance, seats, totals), truth),
                    "national alone": misplaced(totals, truth.sum(0)),
                }
            )
    return pd.DataFrame(cells, columns=["election", "days", "said", "won"]), (
        pd.DataFrame(rows)
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="an accepted nowcast's folder")
    ap.add_argument(
        "--national-dir", help="where the quick model's draws are, or are to be written"
    )
    args = ap.parse_args(argv)
    folder = args.national_dir or tempfile.mkdtemp(prefix="district_seats_")
    if not os.path.isdir(folder) or not os.listdir(folder):
        protocol.quick_national(args.run, folder, S=4000)
    cells, places = replay(folder)
    by_band = cells.groupby(pd.cut(cells.said, BANDS, right=False), observed=True)
    print(
        by_band.agg(seats=("won", "size"), said=("said", "mean"), won=("won", "mean"))
        .round(3)
        .to_string()
    )
    safe = cells[cells.said >= SAFE]
    nights = len(places)
    print(
        f"\nsafe seats: {len(safe) / nights:.0f} a night of {places_total()}, said {safe.said.mean():.1%}, "
        f"won {safe.won.sum()} of {len(safe)}"
    )
    print("\nseats in the wrong district\n" + places.to_string(index=False))
    print(places.iloc[:, 2:].mean().round(1).to_string())


def places_total() -> int:
    return int(load_truth()[2].sum())


if __name__ == "__main__":
    main()
