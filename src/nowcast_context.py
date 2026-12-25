"""What stands behind the live estimate, and what would change it: context.json for the live page.

    python -m src.nowcast_context outputs/ACCEPTED_legislative_nowcast_rw_v1_nobias_20261222_0530

`src/export_nowcast_web.py` writes it beside the estimate, and never waits for it: when something here
fails, the estimate goes out alone and the site leaves these blocks out.

    misses       today's seats if the polls were as wrong as they were in 2022, 2024 and 2025
    lists        today's seats if some parties ran on one list
    polls        what each of the latest polls changed
    firms        the estimate without each firm, and with each party's leans measured only against the
                 firms that ever asked about it
    outside      the seat of a party no poll asks about, which the model therefore leaves out
    governments  how far each governing party stood from its own result, every three months
    distance     how far the polls were from the result, by how long before the vote they were taken

The seats are the page's own: the run's first 2,000 national draws, its seeded district noise and the
four seats abroad as they fell in 2024 and in 2025 (`Seats` checks that it gives back the run's own
draws). What a poll or a firm changes comes from `src/models/poll_rw_fast.py`. Shares are among the
eight parties the model has, in points where they are a change.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.evaluation.backtest import PARTIES, load_truth, make_dataset
from src.models.poll_rw_fast import Variances, national_shares
from src.models.poll_rw_model import RWConfig, RWData, prepare_rw_data
from src.processing.district_swing import (
    add_sqrt_noise,
    add_surprise,
    blend_swing,
    calibrate_sqrt_noise,
    seats_from_district_shares,
)
from src.processing.in_between import carried, carried_before

SCHEMA = 1
ABROAD = (
    "S_2024",
    "S_2025",
)  # how the four seats abroad fall, as on the site (NOWCAST_EMIGRATION_PATTERNS)
BIG = ("PS", "CH", "AD")
MISS_YEARS = ("2022", "2024", "2025")
LISTS = (
    ("AD", "IL"),
    ("PS", "L"),
    ("L", "BE", "CDU", "PAN"),
    ("PS", "L", "BE", "CDU", "PAN"),
)
# Parties that hold a seat and that no poll asks about, and the circle where they hold it; what
# happens to the seat if they keep this much of their share.
OUTSIDE = (("JPP", "Madeira"),)
KEPT = (1.0, 0.75, 0.5)
POLLS_SHOWN = 12
QUARTER_MIN_POLLS = 2
# Days before the vote: the last two weeks, about six months, one to two years, two to three.
WINDOWS = ((0, 14), (120, 240), (365, 730), (730, 1095))
WINDOW_MIN_POLLS = 2
LARGE = 10.0  # points: the parties whose misses are averaged
# Who governed after each election, and with which party's votes.
GOVERNMENTS = (
    ("Sócrates II", "PS", "2009-09-27"),
    ("Passos Coelho", "AD", "2011-06-05"),
    ("Costa I", "PS", "2015-10-04"),
    ("Costa II", "PS", "2019-10-06"),
    ("Costa III", "PS", "2022-01-30"),
    ("Montenegro I", "AD", "2024-03-10"),
    ("Montenegro II", "AD", "2025-05-18"),
)
POLLS_BEFORE = os.path.join("data", "election_night", "polls_before.json")


class ContextError(RuntimeError):
    """What is here does not match the run: better no context than a wrong one."""


# ----------------------------------------------------------------------------------------
# Seats
# ----------------------------------------------------------------------------------------


class Seats:
    """Seats from national shares, drawn as the published run draws them."""

    def __init__(self, run_dir: str, parties: Sequence[str] = PARTIES) -> None:
        from src.data.loaders import load_district_config
        from src.forecast_rw import PLACEHOLDER_ELECTION

        self.parties = list(parties)
        with open(
            os.path.join(run_dir, "seat_forecast_simulations.json"), encoding="utf-8"
        ) as f:
            published = pd.DataFrame(json.load(f)).set_index("original_sample_id")
        with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as f:
            in_between = json.load(f).get("in_between", [])
        n = published.index.nunique()
        self.national = np.load(os.path.join(run_dir, "national_draws.npy"))[:n]

        district, national, seats = load_truth()
        target = pd.Timestamp(PLACEHOLDER_ELECTION)
        last = max(t for t in national if t < target)
        self.last_national = national[last][self.parties].values
        self.last_district = district[last][self.parties].values
        self.surprise = carried(
            in_between,
            last,
            national[last][self.parties],
            district[last][self.parties],
        ).to_numpy()
        self.noise = calibrate_sqrt_noise(
            district,
            national,
            target,
            seats.values,
            surprises=carried_before(national, district) if in_between else None,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            config = load_district_config()
        self.last = last
        self.circles = [str(d) for d in district[last].index]
        self.district_seats = [int(config[d]) for d in self.circles]

        home = self._home(self.national)
        self.abroad = []
        for name in ABROAD:
            rows = published[
                published["diaspora_scenario_applied"] == name
            ].sort_index()
            gap = rows[self.parties].to_numpy(int) - home
            usual = np.round(np.median(gap, axis=0)).astype(int)
            same = (gap == usual).all(1).mean() if len(rows) == n else 0.0
            if usual.sum() != 4 or same < 0.995:
                raise ContextError(
                    f"the seats drawn here are not the run's own ({name}: {same:.1%} alike)"
                )
            self.abroad.append(usual)

    def shares(self, national: np.ndarray) -> np.ndarray:
        """(S, circles, parties) shares in the 20 circles of the mainland, the Azores and Madeira."""
        shares = blend_swing(national, self.last_national, self.last_district)
        shares = add_surprise(shares, self.surprise)
        return add_sqrt_noise(shares, self.noise, np.random.default_rng(0))

    def _home(
        self, national: np.ndarray, lists: Optional[List[List[int]]] = None
    ) -> np.ndarray:
        """(S, lists) seats in those 20 circles."""
        shares = self.shares(national)
        if lists is not None:
            shares = np.stack([shares[:, :, m].sum(-1) for m in lists], axis=-1)
        return seats_from_district_shares(shares, self.district_seats).sum(1)

    def chances(self) -> Dict[str, dict]:
        """Per circle, its seats and how often each party elects at least one, two, three... of them."""
        won = seats_from_district_shares(
            self.shares(self.national), self.district_seats
        )
        out = {}
        for d, (circle, size) in enumerate(zip(self.circles, self.district_seats)):
            reached = (won[:, d, :, None] > np.arange(size)).mean(0)  # (parties, size)
            out[circle] = {
                "seats": size,
                "at_least": {
                    p: [round(float(v), 4) for v in row if v > 0]
                    for p, row in zip(self.parties, reached)
                    if row[0] > 0
                },
            }
        return out

    def draw(self, national: np.ndarray, together: Sequence[str] = ()) -> pd.DataFrame:
        """Seats of each list in every possible result; `together` names parties that share a list."""
        lists = [[p] for p in self.parties if p not in together]
        if together:
            lists.append([p for p in self.parties if p in together])
        members = [[self.parties.index(p) for p in m] for m in lists]
        home = self._home(national, members if together else None)
        rows = [home + np.array([a[m].sum() for m in members]) for a in self.abroad]
        return pd.DataFrame(np.concatenate(rows), columns=["+".join(m) for m in lists])


def shifted(national: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The draws with every party moved by so many shares, none below zero, adding to 1 again."""
    moved = np.clip(national + np.asarray(points), 1e-6, None)
    return moved / moved.sum(1, keepdims=True)


def mean_seats(draws: pd.DataFrame) -> Dict[str, float]:
    return {str(p): round(float(v), 2) for p, v in draws.mean().items()}


def first_place(draws: pd.DataFrame) -> Dict[str, float]:
    """How often each list has more seats than any other; `tie` when two share the most."""
    top = draws.max(axis=1)
    alone = draws.eq(top, axis=0).sum(axis=1) == 1
    won = draws.idxmax(axis=1)[alone].value_counts()
    out = {
        str(p): round(float(c) / len(draws), 4)
        for p, c in won.items()
        if c / len(draws) >= 0.0005
    }
    return {**out, "tie": round(1 - float(alone.mean()), 4)}


# ----------------------------------------------------------------------------------------
# The blocks
# ----------------------------------------------------------------------------------------


def past_misses(parties: Sequence[str] = PARTIES) -> Dict[str, np.ndarray]:
    """What each election gave minus what the polls gave two days before, as shares."""
    with open(POLLS_BEFORE, encoding="utf-8") as f:
        before = json.load(f)["shares"]
    _, national, _ = load_truth()
    result = {
        str(t.year): s[list(parties)] / s[list(parties)].sum()
        for t, s in national.items()
    }
    return {
        year: result[year].to_numpy()
        - np.array([before[year][p] for p in parties]) / sum(before[year].values())
        for year in MISS_YEARS
    }


def misses(seats: Seats, latent: np.ndarray) -> List[dict]:
    """latent: the run's shares before any polling error, so that a past miss takes its place."""
    return [
        {
            "year": int(year),
            "miss": {p: round(100 * float(m), 1) for p, m in zip(seats.parties, miss)},
            "seats": mean_seats(seats.draw(shifted(latent, miss))),
        }
        for year, miss in past_misses(seats.parties).items()
    ]


def joint_lists(seats: Seats) -> List[dict]:
    apart = seats.draw(seats.national)
    out = []
    for parties in LISTS:
        together = seats.draw(seats.national, parties)
        name = "+".join(p for p in seats.parties if p in parties)
        alone = apart[list(parties)]
        out.append(
            {
                "parties": list(parties),
                "apart": round(float(alone.sum(axis=1).mean()), 2),
                "together": round(float(together[name].mean()), 2),
                "first_apart": round(
                    float(
                        (
                            alone.max(axis=1)
                            > apart.drop(columns=list(parties)).max(axis=1)
                        ).mean()
                    ),
                    4,
                ),
                "first_together": first_place(together).get(name, 0.0),
                "majority_together": round(float((together[name] >= 116).mean()), 4),
                "seats": mean_seats(together),
            }
        )
    return out


def outside(seats: Seats, parties: Sequence[tuple] = OUTSIDE) -> List[dict]:
    """How often each party the model leaves out would win its seats again if it kept its share of the
    last election, or part of it, and which parties would have one seat fewer."""
    out = []
    for party, circle in parties:
        k = seats.circles.index(circle)
        size = [seats.district_seats[k]]
        before = _last_share(party, circle, seats)
        shares = seats.shares(seats.national)[:, [k], :]
        without = seats_from_district_shares(shares, size)[:, 0]
        voted = [*(1 - before) * seats.last_district[k], before]
        had = seats_from_district_shares(np.array([[voted]]), size)[0, 0, -1]
        keeps = []
        for part in KEPT:
            mean = part * before
            spread = np.sqrt(mean) * seats.noise
            own = mean + spread * np.random.default_rng(1).standard_normal(len(shares))
            own = np.clip(own, 1e-6, 0.95)[:, None, None]
            together = np.concatenate([shares * (1 - own), own], axis=2)
            won = seats_from_district_shares(together, size)[:, 0]
            lost = (without - won[:, :-1]).mean(0)
            keeps.append(
                {
                    "part": part,
                    "wins": round(float((won[:, -1] > 0).mean()), 4),
                    "from": {
                        p: round(float(x), 3)
                        for p, x in zip(seats.parties, lost)
                        if x >= 0.0005
                    },
                }
            )
        out.append(
            {
                "party": party,
                "circle": circle,
                "year": seats.last.year,
                "of": size[0],
                "had": int(had),
                "share": round(100 * before, 1),
                "keeps": keeps,
            }
        )
    return out


class Estimates:
    """The quick model on any part of the run's polls, on the run's own weeks."""

    def __init__(self, run_dir: str, run: dict) -> None:
        self.variances = Variances.of_run(run_dir)
        self.reference = (run.get("cfg") or {}).get("house_reference", "all")
        with _poll_file(os.path.join(run_dir, "input_polls.csv")):
            self.data = make_dataset(_placeholder(), pd.Timestamp(run["as_of"]))
        polls = self.data.polls_train.copy()
        polls["date"] = pd.to_datetime(polls["date"])
        if len(polls) != int(run["n_polls"]):
            raise ContextError(
                f"{len(polls)} polls here, the run read {run['n_polls']}"
            )
        self.polls = polls.sort_values(["date", "pollster"], kind="stable").reset_index(
            drop=True
        )
        self.target = run["target"]
        feed = pd.read_csv(
            os.path.join(run_dir, "input_polls.csv"), usecols=["pollster"]
        )["pollster"].unique()
        self.printed = {
            name.replace("Pitagórica", "Pitagorica"): name for name in feed
        }  # as the site writes it

    def prepared(self, keep: Optional[np.ndarray] = None) -> RWData:
        polls = self.polls if keep is None else self.polls[keep]
        return prepare_rw_data(
            polls,
            self.data.results_national,
            self.target,
            self.data.historical_election_dates,
            PARTIES,
            RWConfig(bias_sd_prior=1e-3),
        )

    def __call__(self, keep: Optional[np.ndarray] = None) -> np.ndarray:
        return national_shares(self.prepared(keep), self.variances, self.reference)


def poll_log(estimates: Estimates, shown: int = POLLS_SHOWN) -> List[dict]:
    """What each of the last polls changed, taken one at a time in the order of their fieldwork, so
    that the changes add up to the whole move. Newest first."""
    polls, n = estimates.polls, len(estimates.polls)
    order = np.arange(n)
    before = estimates(order < n - shown)
    rows = []
    for i in range(n - shown, n):
        after = estimates(order <= i)
        rows.append(
            {
                "pollster": estimates.printed.get(
                    polls["pollster"][i], str(polls["pollster"][i])
                ),
                "date": str(polls["date"][i].date()),
                "change": _points(after - before),
                "estimate": _percent(after),
            }
        )
        before = after
    return rows[::-1]


def firm_checks(estimates: Estimates, seats: Seats, previous: str) -> dict:
    """The estimate with every firm, and without each firm's polls since the last election."""
    polls = estimates.polls
    recent = polls["date"] > pd.Timestamp(previous)
    full = estimates()

    def row(shares: np.ndarray) -> dict:
        return {
            "shares": _percent(shares),
            "first": first_place(seats.draw(shifted(seats.national, shares - full))),
        }

    firms = []
    for name, group in polls[recent].groupby("pollster"):
        without = estimates(~(recent & (polls["pollster"] == name)).to_numpy())
        firms.append(
            {
                "pollster": estimates.printed.get(name, str(name)),
                "polls": len(group),
                "last": str(group["date"].max().date()),
                **row(without),
            }
        )
    firms.sort(key=lambda r: (-r["polls"], r["pollster"]))
    return {"all": row(full), "without": firms}


def governments(
    polls: pd.DataFrame, today: str, parties: Sequence[str] = PARTIES
) -> List[dict]:
    """The governing party's polls minus the result that put it in office, in points, every three
    months. Each firm counts once in a quarter, however many polls it made."""
    _, national, _ = load_truth()
    result = {
        str(t.date()): 100 * s[list(parties)] / s[list(parties)].sum()
        for t, s in national.items()
    }
    counts = polls[list(parties)].to_numpy(float)
    share = pd.DataFrame(
        100 * counts / counts.sum(1, keepdims=True), columns=list(parties)
    )
    share["date"], share["pollster"] = (
        pd.to_datetime(polls["date"]).to_numpy(),
        polls["pollster"].to_numpy(),
    )
    out = []
    for i, (name, party, start) in enumerate(GOVERNMENTS):
        end = GOVERNMENTS[i + 1][2] if i + 1 < len(GOVERNMENTS) else None
        opened, closed = pd.Timestamp(start), pd.Timestamp(end or today)
        rows = share[
            (share["date"] > opened)
            & ((share["date"] < closed) if end else (share["date"] <= closed))
        ]
        month = (rows["date"] - opened).dt.days / 30.44
        quarters = []
        for quarter, group in rows.groupby((month // 3).astype(int)):
            if len(group) < QUARTER_MIN_POLLS:
                continue
            by_firm = group.groupby("pollster")[party].mean()
            quarters.append(
                {
                    "month": quarter * 3 + 1.5,
                    "gap": round(float(by_firm.mean() - result[start][party]), 1),
                    "polls": len(group),
                    "firms": len(by_firm),
                }
            )
        out.append(
            {
                "name": name,
                "party": party,
                "start": start,
                "end": end,
                "months": round((closed - opened).days / 30.44, 1),
                "result": round(float(result[start][party]), 1),
                "quarters": quarters,
                "next": (
                    round(float(result[end][party] - result[start][party]), 1)
                    if end
                    else None
                ),
                "next_first": bool(result[end].idxmax() == party) if end else None,
            }
        )
    return out


def distance(polls: pd.DataFrame, parties: Sequence[str] = PARTIES) -> List[dict]:
    """How far the average of the polls was from the result, by how long before the vote they were
    taken: the mean miss, in points, over the elections and the parties with a tenth of the vote.
    """
    _, national, _ = load_truth()
    votes = polls[list(parties)].to_numpy(float)
    share = pd.DataFrame(
        100 * votes / votes.sum(1, keepdims=True), columns=list(parties)
    )
    share["date"] = pd.to_datetime(polls["date"]).to_numpy()
    days = sorted(national)
    out = []
    for low, high in WINDOWS:
        gaps, elections = [], set()
        for before, day in zip(days[:-1], days[1:]):
            result = (
                100 * national[day][list(parties)] / national[day][list(parties)].sum()
            )
            left = (day - share["date"]).dt.days
            rows = share[
                (share["date"] > before)
                & (share["date"] < day)
                & (left >= low)
                & (left < high)
            ]
            for party in parties:
                asked = rows.loc[rows[party] > 0, party]
                if len(asked) >= WINDOW_MIN_POLLS and result[party] >= LARGE:
                    gaps.append(abs(float(asked.mean() - result[party])))
                    elections.add(day)
        if gaps:
            out.append(
                {
                    "days": [low, high],
                    "error": round(float(np.mean(gaps)), 1),
                    "elections": len(elections),
                    "cases": len(gaps),
                }
            )
    return out


def build(run_dir: str, previous: str = GOVERNMENTS[-1][2]) -> dict:
    with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as f:
        run = json.load(f)
    seats = Seats(run_dir)
    estimates = Estimates(run_dir, run)
    latent = _latent_shares(run_dir)[: len(seats.national)]
    today = seats.draw(seats.national)
    return {
        "schema": SCHEMA,
        "run": {
            "id": os.path.basename(os.path.normpath(run_dir)),
            "as_of": run["as_of"],
            "last_poll": run["last_poll"],
        },
        "seats": {"mean": mean_seats(today), "first": first_place(today)},
        "misses": misses(seats, latent),
        "lists": joint_lists(seats),
        "polls": poll_log(estimates),
        "firms": firm_checks(estimates, seats, previous),
        "outside": outside(seats),
        "governments": governments(estimates.polls, run["last_poll"]),
        "distance": distance(estimates.polls),
    }


# ----------------------------------------------------------------------------------------


def _last_share(party: str, circle: str, seats: Seats) -> float:
    """The party's share in its circle at the last election, among itself and the model's parties."""
    from src.data.flexible_loaders import load_election_results_flexible

    with contextlib.redirect_stdout(io.StringIO()):
        results = load_election_results_flexible(
            [str(seats.last.date())],
            [*seats.parties, party],
            aggregation_level="district",
        )
    votes = results.set_index("Circulo").loc[circle, [*seats.parties, party]]
    return float(votes[party] / votes.sum())


def _latent_shares(run_dir: str) -> np.ndarray:
    """(chains*draws, P) the run's shares on the target date, before the polling error."""
    import xarray as xr

    post = xr.open_zarr(os.path.join(run_dir, "trace.zarr"), group="posterior")
    return (
        post["share_target"]
        .stack(s=("chain", "draw"))
        .transpose("s", "parties")
        .sel(parties=PARTIES)
        .values
    )


def _placeholder() -> str:
    from src.forecast_rw import PLACEHOLDER_ELECTION

    return PLACEHOLDER_ELECTION


@contextlib.contextmanager
def _poll_file(path: str):
    """Read the polls of `path` as the feed, whatever the environment says."""
    name = "ESTIMADOR_WIKIPEDIA_POLLS"
    was = os.environ.get(name)
    os.environ[name] = os.path.abspath(path)
    try:
        yield
    finally:
        if was is None:
            del os.environ[name]
        else:
            os.environ[name] = was


def _percent(shares: np.ndarray) -> Dict[str, float]:
    return {p: round(100 * float(s), 2) for p, s in zip(PARTIES, shares)}


def _points(change: np.ndarray) -> Dict[str, float]:
    return {p: round(100 * float(c), 2) for p, c in zip(PARTIES, change)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run_dir", help="a forecast_rw output folder, with input_polls.csv")
    ap.add_argument("--out", help="write the JSON here instead of printing it")
    args = ap.parse_args(argv)
    text = json.dumps(build(args.run_dir), ensure_ascii=False, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
