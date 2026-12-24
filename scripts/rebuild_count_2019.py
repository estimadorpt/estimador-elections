"""The count of 6 October 2019, parish by parish: which parishes came in at each five-minute step.

    pip install fpylll
    python scripts/rebuild_count_2019.py <data set folder> --out data/election_night/arrivals_2019.csv

Nobody kept the minute at which each parish was published. For 2019 there is a record of every
district's totals every five minutes, and of the final votes of every parish: Nuno Moniz, "Real-time
Election Results: Portugal 2019", UCI Machine Learning Repository, https://doi.org/10.24432/C5NS5M,
CC BY 4.0. The parishes that came in between two records are the set whose votes add up to what the
totals grew by, in 25 columns of whole numbers (roll, voters, blank, null and every list).

The search goes backwards from the last record, when every parish is in, because the steps are small
there. It tries, in turn: every set of up to six parishes by hashing; larger sets by lattice reduction;
the same allowing small corrections; and, where none is found, the set closest to the official
totals, by swaps. Parishes were also withdrawn and put back with other figures: a step may take one or
two out again. The official totals decide every step, so an error in one does not grow in the next.

Written for each arrival (or withdrawal, `in` = -1): the parish, the time of the first record that
holds it, and how the set was found (`first` for the parishes already in at the first record).
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor
from math import comb

import numpy as np
import pandas as pd

BASE = ["subscribedVoters", "totalVoters", "blankVotes", "nullVotes"]
FIRST = "2019-10-06 20:10:00"  # the first record with results
LARGEST = 60000  # swaps looked at in one pass
rows_of = lambda items, most: itertools.chain.from_iterable(
    itertools.combinations(items, r) for r in range(most + 1)
)


# --- the record ----------------------------------------------------------------------------------


def district(code: str) -> str:
    """Two digits, with Madeira as 30 and the Azores as 40, as the record keys them."""
    return "30" if code[:2] in ("31", "32") else "40" if code >= "41" else code[:2]


def load(folder: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(final votes by parish, totals by district and time), on the same columns."""
    read = lambda name: pd.read_csv(
        os.path.join(folder, f"GoesGold__SourceData__{name}.csv")
    )
    parishes, votes = read("parishes"), read("votes_parishes")
    # the votes have no key: they come in the order of the parishes, a new one where a list repeats
    row, rows, seen, name = -1, [], set(), None
    for place, party in zip(votes.District, votes.Party):
        if place != name or party in seen:
            row, seen, name = row + 1, set(), place
        seen.add(party)
        rows.append(row)
    lists = votes.assign(row=rows).pivot_table(
        index="row", columns="Party", values="Votes", aggfunc="sum"
    )
    final = pd.concat([parishes[BASE], lists.fillna(0)], axis=1).astype(int)
    final.index = parishes.territoryKey.str.replace("LOCAL-", "")
    totals = read("overall_results").query("time >= @FIRST")
    totals["district"] = totals.territoryKey.str.replace("LOCAL-", "").str[:2]
    key = dict(zip(totals.territoryName, totals.district))
    by_list = read("votes").query("time >= @FIRST")
    by_list = by_list.assign(district=by_list.District.map(key)).pivot_table(
        index=["district", "time"], columns="Party", values="Votes", aggfunc="sum"
    )
    totals = totals.set_index(["district", "time"])[["numParishesApproved"] + BASE]
    totals = totals.join(by_list).fillna(0).astype(int)
    return final, totals[["numParishesApproved"] + list(final.columns)]


# --- a set of k parishes that adds up to a total ---------------------------------------------------


def by_hashing(x: np.ndarray, target: np.ndarray, k: int):
    """A set of `k` rows of `x` that adds up to `target`, by matching the sums of its two halves."""
    fits = np.flatnonzero((x <= target).all(1))
    a, b = k // 2, k - k // 2
    if len(fits) < k or comb(len(fits), b) > 6e7:
        return None
    key = np.random.default_rng(1).integers(
        1, 2**61 - 1, size=x.shape[1], dtype=np.int64
    )
    hashed, wanted = (x[fits] * key).sum(1), np.int64((target * key).sum())

    def halves(r: int):
        if r == 0:
            return np.zeros((1, 0), int), np.zeros(1, np.int64)
        sets = np.array(list(itertools.combinations(range(len(fits)), r)), np.int32)
        return sets, hashed[sets].sum(1)

    right, sums = halves(b)
    order = np.argsort(sums)
    left, sums_left = halves(a)
    low = np.searchsorted(sums[order], wanted - sums_left, "left")
    high = np.searchsorted(sums[order], wanted - sums_left, "right")
    for i in np.flatnonzero(high > low):
        for j in range(low[i], high[i]):
            chosen = set(left[i]) | set(right[order[j]])
            rows = fits[sorted(chosen)]
            if len(chosen) == k and (x[rows].sum(0) == target).all():
                return tuple(int(r) for r in rows)
    return None


def by_lattice(
    x: np.ndarray, target: np.ndarray, k: int, seconds: float, near: bool = False
):
    """(difference, set) for `k` rows of `x` that add up to `target`: a short vector of a lattice.

    With `near` the columns may be a little off, for totals that were corrected in the same step.
    """
    from fpylll import BKZ, LLL, IntegerMatrix
    from fpylll.algorithms.bkz2 import BKZReduction

    fits = np.arange(len(x)) if near else np.flatnonzero((x <= target).all(1))
    n, m = len(fits), x.shape[1]
    if n < k:
        return None
    # centre each choice (0 or 1) on the share of the parishes that are chosen, p / q
    q, p = min(
        ((1, 0), (5, 1), (4, 1), (3, 1), (5, 2), (2, 1), (5, 3), (3, 2), (4, 3), (1, 1)),
        key=lambda c: abs(c[1] / c[0] - k / n),
    )  # fmt: skip
    unit, size_weight, weight = (8, 1 << 14, q) if near else (1, 1 << 12, 1 << 12)
    basis = IntegerMatrix(n + 1, n + 2 + m)
    for i in range(n):
        basis[i, i], basis[i, n + 1] = q * unit, size_weight
        basis[n, i] = -p * unit
        for j in range(m):
            basis[i, n + 2 + j] = int(x[fits[i], j]) * weight
    basis[n, n], basis[n, n + 1] = unit, -k * size_weight
    for j in range(m):
        basis[n, n + 2 + j] = -int(target[j]) * weight

    def look():
        best = None
        for r in range(n + 1):
            if abs(basis[r, n]) != unit or basis[r, n + 1] != 0:
                continue
            sign = 1 if basis[r, n] > 0 else -1
            choice = [basis[r, i] * sign // unit + p for i in range(n)]
            if any(c not in (0, q) for c in choice):
                continue
            rows = [int(fits[i]) for i in range(n) if choice[i] == q]
            off = int(np.abs(x[rows].sum(0) - target).sum())
            if len(rows) == k and (near or off == 0) and (not best or off < best[0]):
                best = (off, tuple(rows))
        return best

    start = time.time()
    LLL.reduction(basis)
    best, reduction = look(), BKZReduction(basis)
    for block in (10, 16, 20, 24) if near else (10, 16, 20):
        if best or block >= n or time.time() - start > seconds:
            break
        left = max(3, seconds - (time.time() - start))
        flags = BKZ.AUTO_ABORT | BKZ.MAX_LOOPS | BKZ.MAX_TIME
        reduction(BKZ.Param(block_size=block, max_loops=6, flags=flags, max_time=left))
        best = look()
    return best


def by_swaps(x: np.ndarray, target: np.ndarray, k: int, random, starts: int):
    """(difference, set) for the `k` rows of `x` closest to `target`, swapping one row at a time."""
    n, weight = len(x), 1 / np.sqrt(np.maximum(target, 4.0) + 4)
    if k >= n:
        return int(np.abs(x.sum(0) - target).sum()), tuple(range(n))
    if k <= 2:
        sets = np.array(list(itertools.combinations(range(n), k)))
        off = np.abs(x[sets].sum(1) - target).sum(1)
        return int(off.min()), tuple(int(r) for r in sets[off.argmin()])
    like = np.log(x[:, 1] + 1) - np.log(
        target[1] / k + 1
    )  # parishes of about that size
    chance, best = np.exp(-0.5 * like**2) + 1e-6, (np.inf, None)
    for _ in range(starts):
        on = np.zeros(n, bool)
        on[random.choice(n, k, replace=False, p=chance / chance.sum())] = True
        rest = x[on].sum(0) - target
        cost = (np.abs(rest) * weight).sum()
        while True:
            inside, outside = np.flatnonzero(on), np.flatnonzero(~on)
            if len(inside) * len(outside) > LARGEST:
                inside = random.choice(inside, min(len(inside), 200), replace=False)
                outside = random.choice(outside, min(len(outside), 300), replace=False)
            after = rest - x[inside][:, None] + x[outside][None]
            costs = (np.abs(after) * weight).sum(2)
            i, j = np.unravel_index(costs.argmin(), costs.shape)
            if costs[i, j] >= cost - 1e-9:
                break
            on[inside[i]], on[outside[j]] = False, True
            rest, cost = after[i, j], costs[i, j]
        if cost < best[0]:
            best = (cost, tuple(int(r) for r in np.flatnonzero(on)))
    return int(np.abs(x[list(best[1])].sum(0) - target).sum()), best[1]


# --- one district, from the end of the night to its first record -------------------------------------


def backwards(code: str, final: pd.DataFrame, totals: pd.DataFrame, seconds: float):
    """[(parish, time, 1 in or -1 withdrawn, how it was found)] of one district."""
    random = np.random.default_rng(int(code))
    here = final[[district(c) == code for c in final.index]]
    x, codes = here.values.astype(np.int64), here.index
    record = totals.loc[code].sort_index().query("numParishesApproved > 0")
    number, sums = record.numParishesApproved.values, record.iloc[:, 1:].values
    times = [t[11:16] for t in record.index]
    changes = [0] + [
        i
        for i in range(1, len(record))
        if (record.values[i] != record.values[i - 1]).any()
    ]
    none, start = np.zeros(x.shape[1], np.int64), time.time()
    counted = set(range(len(x)))
    # differences not yet explained: corrections made in one step may belong to the parish of another
    pending = [d for d in [x.sum(0) - sums[-1]] if d.any()]
    out = []

    def step(k: int, grew: np.ndarray, late: bool):
        """(set that came in, set withdrawn, pending differences used, how)."""
        pool, gone = sorted(counted), sorted(set(range(len(x))) - counted)
        put = lambda rows: tuple(pool[r] for r in rows)
        back = lambda rows: x[list(rows)].sum(0) if rows else none
        for withdrawn in rows_of(gone, 0 if late else 1):
            q, b = k + len(withdrawn), len(withdrawn)
            if q < 0 or (late and q > 4):
                continue
            for used in rows_of(range(len(pending)), 0 if b else 2):
                target = grew + sum((pending[u] for u in used), none) + back(withdrawn)
                if (target < 0).any():
                    continue
                if q == 0:
                    rows = None if target.any() else ()
                elif q <= (8 if len(pool) <= 100 else 6 if len(pool) <= 200 else 5):
                    rows = by_hashing(x[pool], target, q)
                else:
                    found = by_lattice(x[pool], target, q, 1.5 if b else seconds)
                    rows = found and found[1]
                if rows is not None:
                    return put(rows), withdrawn, used, "exact"
        if k > 3 and not late:
            for used in rows_of(range(len(pending)), 1):
                target = grew + sum((pending[u] for u in used), none)
                found = by_lattice(x[pool], target, k, seconds, near=True)
                if found and found[0] <= max(120, 0.02 * target[1]):
                    return put(found[1]), (), used, "near"
        best = None
        for b in range(max(0, -k), 3):
            if comb(len(gone), b) > (3000 if k + b == 0 else 60):
                continue
            for withdrawn in itertools.combinations(gone, b):
                target, q = grew + back(withdrawn), k + b
                if q == 0:
                    off, rows = int(np.abs(target).sum()), ()
                elif (target[:2] <= 0).any():
                    continue
                else:
                    off, rows = by_swaps(x[pool], target, q, random, 4 if b else 30)
                if best is None or off + 60 * b < best[0]:
                    best = (off + 60 * b, put(rows), withdrawn)
        return best[1], best[2], (), "closest"

    for now, before in zip(changes[:0:-1], changes[-2::-1]):
        k, grew = int(number[now] - number[before]), sums[now] - sums[before]
        if k == 0:
            pending.append(grew)
            continue
        came, withdrawn, used, how = step(k, grew, time.time() - start > 25 * seconds)
        rest = grew + sum((pending[u] for u in used), none)
        rest = rest + x[list(withdrawn)].sum(0) - x[list(came)].sum(0)
        pending = [d for i, d in enumerate(pending) if i not in used]
        pending += [rest] if rest.any() else []
        if len(pending) > 4:
            pending = [pending[0] + pending[1]] + pending[2:]
        counted.difference_update(came)
        counted.update(withdrawn)
        out += [(codes[p], times[now], 1, how) for p in came]
        out += [(codes[p], times[now], -1, how) for p in withdrawn]
    return out + [(codes[p], times[changes[0]], 1, "first") for p in sorted(counted)]


def check(arrivals: pd.DataFrame, final: pd.DataFrame, totals: pd.DataFrame):
    """Parishes and voters counted at each time, rebuilt against official."""
    clock = lambda t: (int(t[:2]) + 24 * (int(t[:2]) < 12)) * 60 + int(t[3:5])
    districts = totals[totals.index.get_level_values(0) != "50"].reset_index()
    for t, official in districts.groupby("time"):
        if not t[11:16].endswith(("00", "30")):
            continue
        so_far = arrivals[arrivals.time.map(clock) <= clock(t[11:16])]
        n = so_far.groupby("code")["in"].sum()
        voters = final.totalVoters.reindex(n[n > 0].index).sum()
        print(
            f"{t[11:16]}  parishes {int((n > 0).sum()):5d} of {official.numParishesApproved.sum():5d}"
            f"  voters {voters:8d} against {official.totalVoters.sum():8d}"
        )


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("folder", help="the unpacked data set (UCI 513)")
    a.add_argument("--out", default="data/election_night/arrivals_2019.csv")
    a.add_argument("--districts", default=None, help="only these, comma-separated")
    a.add_argument("--seconds", type=float, default=4, help="for one lattice")
    a.add_argument("--jobs", type=int, default=4)
    a = a.parse_args()
    final, totals = load(a.folder)
    codes = (
        a.districts.split(",")
        if a.districts
        else sorted({district(c) for c in final.index})
    )
    with ProcessPoolExecutor(a.jobs) as pool:
        found = pool.map(
            backwards, codes, [final] * len(codes), [totals] * len(codes), [a.seconds] * len(codes)
        )  # fmt: skip
        rows = [r for rows in found for r in rows]
    arrivals = pd.DataFrame(rows, columns=["code", "time", "in", "how"])
    arrivals["night"] = arrivals.time.map(lambda t: (t < "12:00", t))
    arrivals = arrivals.sort_values(["night", "code"]).drop(columns="night")
    arrivals.to_csv(a.out, index=False)
    print(arrivals.how.value_counts().to_string())
    if not a.districts:
        check(arrivals, final, totals)


if __name__ == "__main__":
    main()
