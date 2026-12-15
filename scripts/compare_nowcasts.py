"""Compare two random-walk nowcasts: shares, seats, P(most seats), house effects and Monte Carlo error.

    python -m scripts.compare_nowcasts <run A> <run B> [--names A B] [--out report.md]

It reads the run folders and writes nothing to them.
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from src.evaluation.backtest import PARTIES

SHOW = ["PS", "CH", "AD", "IL", "L", "CDU", "BE", "PAN"]


def hdi(x, mass=0.9):
    """Shortest interval holding `mass` of the draws."""
    s = np.sort(np.asarray(x))
    k = int(np.ceil(mass * len(s)))
    i = np.argmin(s[k - 1:] - s[: len(s) - k + 1])
    return s[i], s[i + k - 1]


def load(path):
    import arviz as az
    import xarray as xr

    warnings.filterwarnings("ignore")
    post = xr.open_zarr(os.path.join(path, "trace.zarr"), group="posterior", consolidated=False).load()
    draws = pd.DataFrame(np.load(os.path.join(path, "national_draws.npy")), columns=list(PARTIES)) * 1.0
    if draws.sum(axis=1).median() < 2:
        draws *= 100
    summary = pd.read_csv(os.path.join(path, "national_summary.csv"), index_col=0)
    off = (draws.mean() - summary["mean"]).abs().max()
    if off > 0.02:
        raise ValueError(f"{path}: the draws' columns do not match national_summary.csv (off by {off:.2f})")
    seats = pd.read_csv(os.path.join(path, "total_seat_samples_direct_last_poll.csv"))[SHOW]
    share = post["share_target"] * 100
    mcse = az.mcse(share.to_dataset(name="s"))["s"].to_series()
    return dict(path=path, run=json.load(open(os.path.join(path, "run.json"))), draws=draws, seats=seats,
                latent=share.mean(("chain", "draw")).to_series(), mcse=mcse, post=post)


def most_seats(seats):
    """P(strictly most seats) by party, and P(tie for first)."""
    top = seats.eq(seats.max(axis=1), axis=0)
    alone = top.sum(axis=1) == 1
    return top[alone].sum() / len(seats), 1 - alone.mean()


def batch_se(values, batches=40):
    """Monte Carlo standard error of a mean, from batches of consecutive draws."""
    means = [b.mean() for b in np.array_split(np.asarray(values, dtype=float), batches)]
    return np.std(means, ddof=1) / np.sqrt(batches)


def leads(seats, party):
    others = seats.drop(columns=party).max(axis=1)
    return seats[party] > others


def house_pp(r):
    """House effects in points at the run's own latest shares: (pollster, party) mean and sd."""
    post = r["post"]
    base = post["share_target"].mean(("chain", "draw"))
    e = base * np.exp(post["house"])
    pp = (100 * (e / e.sum("parties") - base)).transpose("chain", "draw", "pollsters", "parties")
    return pp.mean(("chain", "draw")).to_pandas(), pp.std(("chain", "draw")).to_pandas()


def table(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def report(a, b, na, nb, house_min=0.3):
    out = []
    g = []
    for r, n in ((a, na), (b, nb)):
        d, gate = r["run"]["diagnostics"], r["run"]["gate"]
        ok = d["max_rhat"] < gate["max_rhat"] and min(d["min_ess_bulk"], d["min_ess_tail"]) > gate["min_ess"] and d["divergences"] == 0
        g.append((n, r["run"]["n_polls"], r["run"]["n_polls_since_last_election"], f"{d['max_rhat']:.4f}",
                  f"{min(d['min_ess_bulk'], d['min_ess_tail']):.0f}", d["divergences"], "passes" if ok else "FAILS"))
    out += ["### Runs", table(g, ["run", "polls", "since May 2025", "max R-hat", "min ESS", "divergences", "gate"])]

    rows = []
    for p in SHOW:
        x, y = a["draws"][p], b["draws"][p]
        (l1, h1), (l2, h2) = np.percentile(x, [5, 95]), np.percentile(y, [5, 95])
        rows.append((p, f"{x.mean():.1f} ({l1:.1f} to {h1:.1f})", f"{y.mean():.1f} ({l2:.1f} to {h2:.1f})",
                     f"{y.mean() - x.mean():+.2f}", f"{b['latent'][p] - a['latent'][p]:+.2f}",
                     f"{np.hypot(a['mcse'][p], b['mcse'][p]):.2f}"))
    out += ["### National shares, mean and 90% interval",
            table(rows, ["party", na, nb, "difference", "difference before polling error", "its Monte Carlo error"])]

    rows = []
    for p in SHOW:
        x, y = a["seats"][p], b["seats"][p]
        (l1, h1), (l2, h2) = hdi(x), hdi(y)
        rows.append((p, f"{x.mean():.1f} ({l1:.0f} to {h1:.0f})", f"{y.mean():.1f} ({l2:.0f} to {h2:.0f})",
                     f"{y.mean() - x.mean():+.1f}"))
    out += ["### Seats, mean and 90% HDI", table(rows, ["party", na, nb, "difference"])]

    (pa, ta), (pb, tb) = most_seats(a["seats"]), most_seats(b["seats"])
    rows = [(p, f"{100 * pa[p]:.1f}%", f"{100 * pb[p]:.1f}%", f"{100 * (pb[p] - pa[p]):+.1f}",
             f"{100 * np.hypot(batch_se(leads(a['seats'], p)), batch_se(leads(b['seats'], p))):.1f}")
            for p in SHOW if max(pa[p], pb[p]) > 0.0005]
    rows.append(("tie for first", f"{100 * ta:.1f}%", f"{100 * tb:.1f}%", f"{100 * (tb - ta):+.1f}", ""))
    out += ["### P(most seats)", table(rows, ["party", na, nb, "difference, pp", "its Monte Carlo error"])]

    (ma, sa), (mb, _) = house_pp(a), house_pp(b)
    both = [p for p in ma.index if p in mb.index]
    moved = (mb.loc[both, ma.columns] - ma.loc[both]).stack()
    big = moved[moved.abs() >= house_min].sort_values(key=abs, ascending=False)
    rows = [(j, p, f"{ma.loc[j, p]:+.2f}", f"{mb.loc[j, p]:+.2f}", f"{v:+.2f}", f"{sa.loc[j, p]:.2f}") for (j, p), v in big.items()]
    new = [p for p in mb.index if p not in ma.index]
    out += [f"### House effects that moved by {house_min} points or more",
            f"In points at the latest national shares. {len(big)} of {len(moved)}; the median move is "
            f"{moved.abs().median():.2f} and the largest {moved.abs().max():.2f}."
            + (f" Pollsters only in the second run: {', '.join(new)}." if new else ""),
            table(rows, ["pollster", "party", na, nb, "move", "posterior sd"]) if rows else "None."]
    return "\n\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--out")
    args = ap.parse_args()
    text = report(load(args.a), load(args.b), *args.names)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
