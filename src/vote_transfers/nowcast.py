"""Where the last election's voters are now, for estimador.pt/pt/eleicoes/proximas-legislativas/quem-mudou.

    pixi run python -m src.vote_transfers.nowcast --web <estimador-web checkout> --tables <tables.csv>

Reads the live estimate already exported to the web checkout (nowcast.json and the seat draws, which
carry each draw's national vote) and the surveys' tables (tables.py), fits the joint model and writes
vote_transfers.json beside nowcast.json. `--out` writes it elsewhere, for a look without publishing.

Every table counts the people who would vote today. The margins carry the surveys' sampling and bias,
how many switchers forget, the polling error of the live estimate, and how many of today's voters did
not vote last time.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import date, datetime, timezone
from typing import List, Optional

import numpy as np

from . import ABSTAINED, CATEGORIES, OTHER, PARTIES
from .model import TransferModel
from .results import national_result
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


class TransfersRefused(RuntimeError):
    """The table must not be published; the message says why."""


def columns_of(shares: np.ndarray, other: float) -> np.ndarray:
    """Today's nine shares and the empty column, from the eight parties' shares (any scale)."""
    shares = np.asarray(shares, float)
    voters = shares / shares.sum(-1, keepdims=True) * (1 - other)
    tail = np.broadcast_to([other, NOBODY], voters.shape[:-1] + (2,))
    full = np.concatenate([voters, tail], -1)
    return full / full.sum(-1, keepdims=True)


def shares_on(trend: dict, day: str) -> np.ndarray:
    """The live estimate's average on a day, straight between its weeks."""
    at = [date.fromisoformat(d).toordinal() for d in trend["dates"]]
    x = date.fromisoformat(day).toordinal()
    return np.array([np.interp(x, at, trend["parties"][p]["mean"]) for p in PARTIES])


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


def estimate(nowcast: dict, seats: List[dict], tables: List[Table], memory: bool = True, draws: int = DRAWS):
    """The fitted model and its draws of the table on the live estimate's margins."""
    if len(tables) < MIN_SURVEYS:
        raise TransfersRefused(f"{len(tables)} tables of vote by earlier vote; at least {MIN_SURVEYS} are needed")
    rng = np.random.default_rng(SEED)
    result = national_result(PREVIOUS_YEAR)
    before = np.array([result[c] for c in CATEGORIES[:-1]])
    other = result[OTHER]
    mean = {r["party"]: r["mean"] for r in nowcast["national"]}
    today = columns_of(np.array([mean[p] for p in PARTIES]), other)
    seen = np.array([columns_of(shares_on(nowcast["trend"], t.middle), other) for t in tables])
    rows = np.append(before * (1 - NEW_VOTERS), NEW_VOTERS)
    model = TransferModel([t.survey for t in tables], rows, today, len(CATEGORIES) - 1, memory, seen).fit()
    votes = national_draws(seats)
    cols = columns_of(votes[rng.integers(0, len(votes), draws)], other)
    return model, model.draws(draws, earlier_margins(before, rng, draws), cols, seed=SEED)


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


def _head() -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or None


def build(nowcast: dict, seats: List[dict], tables: List[Table], history: Optional[list] = None) -> dict:
    """What the website reads."""
    model, drawn = estimate(nowcast, seats, tables)
    check(drawn, nowcast)
    # For the log only: the polls barely move these from the prior, so they say little about a house.
    print(f"switchers who forget: {model.forget}")
    _, plain = estimate(nowcast, seats, tables, memory=False)
    check(plain, nowcast)
    moves, nobody_forgot = summarise(drawn), summarise(plain)["to"]
    people = {c: sum(t.people.get(c, 0) for t in tables) for c in CATEGORIES}
    asked = [c for c in CATEGORIES if people[c] >= MIN_PEOPLE]
    run = nowcast["run"]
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
            "made_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        },
        "parties": sorted(PARTIES, key=lambda p: -{r["party"]: r["mean"] for r in nowcast["national"]}[p]),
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
        # The same estimate if nobody forgot: the middle figures only, for the method note.
        "if_nobody_forgot": {c: {b: v[0] for b, v in nobody_forgot[c].items()} for c in asked},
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
