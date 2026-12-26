"""Where the last election's voters are now, for estimador.pt/pt/eleicoes/proximas-legislativas/quem-mudou.

    pixi run python -m src.vote_transfers.nowcast --web <estimador-web checkout> --tables <tables.csv>

Reads the live estimate already exported to the web checkout (nowcast.json and the seat draws, which
carry each draw's national vote) and the surveys' tables (tables.py), fits the joint model and writes
vote_transfers.json beside nowcast.json. `--out` writes it elsewhere, for a look without publishing.

Every table counts the people who would vote today. The margins carry the surveys' sampling and bias,
how many switchers forget, the polling error of the live estimate, and how many of today's voters did
not vote last time.

The links move between the first survey and the last, so the same fit also says where those voters stood
in every month since (`months`), and how that changed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import ABSTAINED, CATEGORIES, OTHER, PARTIES
from .model import FORGET_LOC, FORGET_SCALE, TransferModel
from .results import least_changed, national_result
from .tables import Table, read_tables

NOWCAST_DIR = os.path.join("elections", "legislative-nowcast")
SCHEMA = 2
PREVIOUS_YEAR = 2025
DRAWS, SEED = 1500, 7
# People who did not vote last time, among those who would vote today. Only a prior: no poll fixes it.
NEW_VOTERS, NEW_VOTERS_SD, NEW_VOTERS_RANGE = 0.14, 0.30, (0.04, 0.35)
TURNOUT_SD = 0.10  # how differently each party's earlier voters would turn out or stay undecided
NOBODY = 1e-6  # today's column of non-voters: the table is of voters
MIN_SURVEYS = 3
MIN_PEOPLE = 100  # in all the polls together; the choices of a smaller group are not published
NET_FLOOR = 0.2  # points; smaller exchanges are not listed
LARGE = 3  # the parties followed month by month
MONTH_DAY = 15  # the day each past month is read on
SMALLEST = 0.001  # of the vote; a past share never falls below it
PAIRS = ((2019, 2022), (2022, 2024), (2024, 2025))  # past elections, for the least that must have changed


class TransfersRefused(RuntimeError):
    """The table must not be published; the message says why."""


def columns_of(shares: np.ndarray, other: float) -> np.ndarray:
    """Today's nine shares and the empty column, from the eight parties' shares (any scale)."""
    shares = np.asarray(shares, float)
    voters = shares / shares.sum(-1, keepdims=True) * (1 - other)
    tail = np.broadcast_to([other, NOBODY], voters.shape[:-1] + (2,))
    full = np.concatenate([voters, tail], -1)
    return full / full.sum(-1, keepdims=True)


def shares_on(trend: dict, day: str, line: str = "mean") -> np.ndarray:
    """The live estimate's average on a day (or its `low` or `high` line), straight between its weeks."""
    at = [date.fromisoformat(d).toordinal() for d in trend["dates"]]
    x = date.fromisoformat(day).toordinal()
    return np.array([np.interp(x, at, trend["parties"][p][line]) for p in PARTIES])


def past_draws(nowcast: dict, day: str, today: np.ndarray, apart: np.ndarray) -> np.ndarray:
    """The national vote on a past day: that day's average with as much doubt as today's estimate. The error polls make
    in the end is the same on every day, so it comes from the same draws as today; the average's own doubt, which is
    how wide the trend's band is beside the estimate's, comes from draws of its own."""
    trend = nowcast["trend"]
    band = {r["party"]: r["hi90"] - r["lo90"] for r in nowcast["national"]}
    own = (shares_on(trend, day, "high") - shares_on(trend, day, "low")) / np.array([band[p] for p in PARTIES])
    own = np.clip(own, 0, 1)
    doubt = np.sqrt(1 - own**2) * (today - today.mean(0)) + own * (apart - apart.mean(0))
    return np.maximum(shares_on(trend, day) + doubt, SMALLEST)


def national_draws(seats: List[dict]) -> np.ndarray:
    """The estimate's own draws of the national vote, one row per model draw."""
    seen = {}
    for row in seats:
        if "vote" not in row:
            raise TransfersRefused("the seat draws carry no national vote")
        seen.setdefault(row["original_sample_id"], row["vote"])
    return np.array([[v[p] for p in PARTIES] for v in seen.values()])


def earlier_margins(previous: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """Last time's vote of the people who would vote today, drawn `n` times."""
    new = np.clip(NEW_VOTERS * np.exp(rng.normal(-(NEW_VOTERS_SD**2) / 2, NEW_VOTERS_SD, n)), *NEW_VOTERS_RANGE)
    voted = previous * np.exp(rng.normal(0, TURNOUT_SD, (n, len(previous))))
    return np.c_[voted / voted.sum(1, keepdims=True) * (1 - new)[:, None], new]


def _spread(x: np.ndarray, digits: int = 1) -> List[float]:
    return [round(float(v), digits) for v in (x.mean(), *np.percentile(x, [5, 95]))]


def summarise(tables: np.ndarray) -> dict:
    """Means (they add up to 100) and 90% ranges of the draws: where each group went, where each party's voters came
    from, and the net exchange between every two parties in points of today's vote."""
    voters = CATEGORIES[:-1]
    t = 100 * tables[:, :, : len(voters)]
    to, came = 100 * t / t.sum(2, keepdims=True), 100 * t / t.sum(1, keepdims=True)
    net = []
    for i, a in enumerate(PARTIES):
        for j, b in enumerate(PARTIES[i + 1 :], i + 1):
            flow = t[:, i, j] - t[:, j, i]
            loser, winner = (a, b) if flow.mean() >= 0 else (b, a)
            points = _spread(flow if loser == a else -flow, 2)
            if points[0] >= NET_FLOOR:
                net.append({"from": loser, "to": winner, "points": points})
    net.sort(key=lambda r: -r["points"][0])
    return {
        "to": {a: {b: _spread(to[:, i, j]) for j, b in enumerate(voters)} for i, a in enumerate(CATEGORIES)},
        "from": {b: {a: _spread(came[:, i, j]) for i, a in enumerate(CATEGORIES)} for j, b in enumerate(voters)},
        "net": net,
    }


def years(day: str) -> float:
    return date.fromisoformat(day).toordinal() / 365.25


def estimate(
    nowcast: dict, seats: List[dict], tables: List[Table], memory: bool = True, draws: int = DRAWS
) -> Tuple[TransferModel, Callable[..., np.ndarray]]:
    """The fitted model, and its draws of the table today or on a past day. The links, the turnout and the new voters
    are the same draw by draw on every day, so the change between two days can be read from them."""
    if len(tables) < MIN_SURVEYS:
        raise TransfersRefused(f"{len(tables)} tables of vote by earlier vote; at least {MIN_SURVEYS} are needed")
    result = national_result(PREVIOUS_YEAR)
    before = np.array([result[c] for c in CATEGORIES[:-1]])
    other = result[OTHER]
    mean = {r["party"]: r["mean"] for r in nowcast["national"]}
    today = columns_of(np.array([mean[p] for p in PARTIES]), other)
    seen = np.array([columns_of(shares_on(nowcast["trend"], t.middle), other) for t in tables])
    rows = np.append(before * (1 - NEW_VOTERS), NEW_VOTERS)
    surveys, when = [t.survey for t in tables], [years(t.middle) for t in tables]
    model = TransferModel(surveys, rows, today, len(CATEGORIES) - 1, memory, seen, when).fit()
    votes = national_draws(seats)
    rng = np.random.default_rng(SEED)
    earlier, votes_today = earlier_margins(before, rng, draws), votes[rng.integers(0, len(votes), draws)]

    def on(day: Optional[str] = None) -> np.ndarray:
        shares, when = votes_today, None
        if day is not None:
            when = years(day)
            rng = np.random.default_rng([SEED, date.fromisoformat(day).toordinal()])
            shares = past_draws(nowcast, day, votes_today, votes[rng.integers(0, len(votes), draws)])
        return model.draws(draws, earlier, columns_of(shares, other), SEED + 1, when)

    return model, on


def month_days(tables: List[Table]) -> List[str]:
    """The day of the first survey, then the middle of every month until the last."""
    first, last = min(t.middle for t in tables), max(t.middle for t in tables)
    days, at = [first], date.fromisoformat(first).replace(day=MONTH_DAY)
    while True:
        at = (at.replace(day=1) + timedelta(days=32)).replace(day=MONTH_DAY)
        if at.isoformat() >= last:
            return days
        days.append(at.isoformat())


def by_month(on: Callable[..., np.ndarray], today: np.ndarray, days: List[str], as_of: str, parties) -> dict:
    """Of 100 of each party's earlier voters who would vote: whom they chose on each day and today, and the
    change from the first day to today."""
    voters = CATEGORIES[:-1]

    def share(tables):
        rows = tables[:, [CATEGORIES.index(p) for p in parties], : len(voters)]
        return 100 * rows / rows.sum(2, keepdims=True)

    def each(value) -> dict:
        return {a: {b: value(i, j) for j, b in enumerate(voters)} for i, a in enumerate(parties)}

    found = [share(on(day)) for day in days] + [share(today)]
    change = found[-1] - found[0]
    return {
        "dates": days + [as_of],
        "to": each(lambda i, j: [_spread(x[:, i, j]) for x in found]),
        "change": each(lambda i, j: _spread(change[:, i, j])),
    }


def check(tables: np.ndarray, nowcast: dict) -> None:
    """The draws must be tables of today's vote: finite, adding to one, on the estimate's shares."""
    if not np.isfinite(tables).all() or (tables < 0).any():
        raise TransfersRefused("the draws hold numbers that are not votes")
    if np.abs(tables.sum((1, 2)) - 1).max() > 1e-3:
        raise TransfersRefused("the draws do not add up to one")
    today = tables[:, :, : len(PARTIES)].sum(1)
    today = (today / today.sum(1, keepdims=True)).mean(0)
    mean = {r["party"]: r["mean"] for r in nowcast["national"]}
    gap = max(abs(today[i] - mean[p]) for i, p in enumerate(PARTIES))
    if gap > 0.01:
        raise TransfersRefused(f"a party is {100 * gap:.1f} points away from the live estimate")


def assumed_forgetting() -> List[int]:
    """Of 100 switchers, how many the polls are taken to miss before any is read, and the 90% range."""
    return [round(100 / (1 + np.exp(-FORGET_LOC - z * FORGET_SCALE))) for z in (0, -1.645, 1.645)]


def _head() -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or None


def build(nowcast: dict, seats: List[dict], tables: List[Table], history: Optional[list] = None) -> dict:
    """What the website reads."""
    model, on = estimate(nowcast, seats, tables)
    drawn = on()
    check(drawn, nowcast)
    # For the log only: the polls barely move the first from its prior, so they say little about a house.
    print(f"switchers who forget: {model.forget}")
    print("size of the links' steps:", {f.walk: round(f.weight, 2) for f in model.fits})
    plain = estimate(nowcast, seats, tables, memory=False)[1]()
    check(plain, nowcast)
    moves, nobody_forgot = summarise(drawn), summarise(plain)["to"]
    people = {c: sum(t.people.get(c, 0) for t in tables) for c in CATEGORIES}
    asked = [c for c in CATEGORIES if people[c] >= MIN_PEOPLE]
    run = nowcast["run"]
    mean = {r["party"]: r["mean"] for r in nowcast["national"]}
    parties = sorted(PARTIES, key=lambda p: -mean[p])
    out = {
        "schema": SCHEMA,
        "kind": "vote-transfers",
        "run": {
            "nowcast": run["id"],
            "as_of": run["as_of"],
            "last_poll": run["last_poll"],
            "previous": nowcast["previous"]["date"],
            "code": _head(),
            "draws": len(drawn),
            "new_voters": NEW_VOTERS,
            "memory": assumed_forgetting(),
            "made_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        },
        "parties": parties,
        "surveys": sorted(
            (
                {"house": t.survey.house, "fieldwork_start": t.fieldwork_start, "fieldwork_end": t.fieldwork_end}
                for t in tables
            ),
            key=lambda s: s["fieldwork_end"],
        ),
        "people": {c: round(people[c]) for c in asked},
        "to": {c: moves["to"][c] for c in asked},
        "from": moves["from"],
        "net": moves["net"],
        "months": by_month(on, drawn, month_days(tables), run["as_of"], parties[:LARGE]),
        # The same estimate if nobody forgot: the middle figures only, for the method note.
        "if_nobody_forgot": {c: {b: v[0] for b, v in nobody_forgot[c].items()} for c in asked},
        # From the official results alone, of 100 people on the mainland's roll.
        "least_changed": [{"from": a, "to": b, "people": round(least_changed(a, b), 1)} for a, b in PAIRS],
    }
    if history:
        out["history"] = history
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--web", required=True, help="the estimador-web checkout that holds the exported estimate")
    ap.add_argument("--tables", required=True, help="the surveys' tables (estimador-data, private)")
    ap.add_argument("--history", help="earlier pairs of elections, as JSON (estimador-data, private)")
    ap.add_argument("--out", help="write here instead of into the web checkout")
    args = ap.parse_args(argv)
    public = os.path.join(args.web, "public", "data", NOWCAST_DIR)
    with open(os.path.join(public, "nowcast.json"), encoding="utf-8") as f:
        nowcast = json.load(f)
    with open(
        os.path.join(args.web, "data", "build-only", NOWCAST_DIR, "seat_forecast_simulations.json"), encoding="utf-8"
    ) as f:
        seats = json.load(f)
    history = None
    if args.history:
        with open(args.history, encoding="utf-8") as f:
            history = json.load(f)
    try:
        out = build(nowcast, seats, read_tables(args.tables), history)
    except (TransfersRefused, ValueError, RuntimeError) as e:
        print(f"TRANSFERS REFUSED: {e}", file=sys.stderr)
        return 2
    path = args.out or os.path.join(public, "vote_transfers.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)
    print(f"wrote {path}: {len(out['surveys'])} tables, polls to {out['run']['last_poll']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
