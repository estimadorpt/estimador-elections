"""The estimates the site has published, one per date, for whoever wants to cite them or download them.

    python -m src.nowcast_history --web ~/code/estimador-web-nowcast-publish             # add the one in the checkout
    python -m src.nowcast_history --web ~/code/estimador-web-nowcast-publish --rebuild   # from the checkout's git log

`src/export_nowcast_web.py` adds each new estimate by itself, with any published since the last one in the file. A row
is what the page printed for that date: when a date was exported more than once, the last one stays. Seats follow the site's own rule (estimador-web
`src/lib/nowcast-summary.ts`): the mean over the draws with the emigration's seats as in 2024 and in 2025, filled to 230
by the largest remainder, and the central 90% of the draws. Vote shares are the means among the eight modelled parties,
rounded so that they add up to 100.

Written beside nowcast.json: history.json, which the page reads, and history.csv, one line per date and party.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import subprocess
import sys

import numpy as np

FOLDER = "public/data/elections/legislative-nowcast"
NOWCAST = f"{FOLDER}/nowcast.json"
DRAWS = "data/build-only/elections/legislative-nowcast/seat_forecast_simulations.json"
EMIGRATION = ("S_2024", "S_2025")
SEATS = 230
HOUSE_ORDER = (
    "BE",
    "CDU",
    "L",
    "PAN",
    "PS",
    "AD",
    "IL",
    "CH",
)  # who comes first when two remainders are equal
COLUMNS = "date last_poll polls party seats seats_low seats_high votes votes_low votes_high most_seats".split()


def to_total(values: list[float], total: int) -> list[int]:
    """Whole numbers that add up to `total`, by the largest remainder (the first of two equal ones)."""
    floors = [math.floor(v) for v in values]
    order = sorted(range(len(values)), key=lambda i: floors[i] - values[i])
    for i in order[: total - sum(floors)]:
        floors[i] += 1
    return floors


def at(ordered: np.ndarray, share: float) -> int:
    """The value at that share of the sorted draws, the one the page takes."""
    return int(ordered[min(len(ordered) - 1, int(len(ordered) * share))])


def entry(nowcast: dict, draws: list[dict]) -> dict:
    """One estimate as the page printed it. The arithmetic is the page's own, step by step, so that a share halfway
    between two tenths falls on the same side in both."""
    run, national = nowcast["run"], nowcast["national"]
    parties = sorted(
        (row["party"] for row in national),
        key=lambda p: HOUSE_ORDER.index(p) if p in HOUSE_ORDER else 99,
    )
    seats = np.array(
        [
            [d.get(p, 0) for p in parties]
            for d in draws
            if d["diaspora_scenario_applied"] in EMIGRATION
        ]
    )
    ordered, most = np.sort(seats, axis=0), seats.max(axis=1)
    alone = (seats == most[:, None]).sum(axis=1) == 1
    whole = dict(
        zip(parties, to_total((seats.sum(axis=0) / len(seats)).tolist(), SEATS))
    )
    votes = to_total([row["mean"] * 100 / 0.1 for row in national], 1000)
    return {
        "date": run["as_of"],
        "last_poll": run["last_poll"],
        "polls": run["polls_since_previous"],
        "run": run["id"],
        # which firms the leans were measured against: the page says from which date it changed
        "house_reference": run.get("house_reference", "all"),
        "parties": {
            row["party"]: {
                "seats": [
                    whole[row["party"]],
                    at(ordered[:, k], 0.05),
                    at(ordered[:, k], 0.95),
                ],
                "votes": [
                    share / 10,
                    *(
                        math.floor(1000 * row[end] + 0.5) / 10
                        for end in ("lo90", "hi90")
                    ),
                ],
                "most_seats": round(float(((seats[:, k] == most) & alone).mean()), 4),
            }
            for row, share in zip(national, votes)
            for k in [parties.index(row["party"])]
        },
    }


def merge(estimates: list[dict], new: dict) -> list[dict]:
    """The list with `new` in the place of its date's, oldest first."""
    return sorted(
        [e for e in estimates if e["date"] != new["date"]] + [new],
        key=lambda e: e["date"],
    )


def as_csv(estimates: list[dict]) -> str:
    out = io.StringIO()
    rows = csv.writer(out, lineterminator="\n")
    rows.writerow(COLUMNS)
    for e in estimates:
        for party, r in sorted(
            e["parties"].items(), key=lambda item: -item[1]["votes"][0]
        ):
            rows.writerow(
                [
                    e["date"],
                    e["last_poll"],
                    e["polls"],
                    party,
                    *r["seats"],
                    *r["votes"],
                    r["most_seats"],
                ]
            )
    return out.getvalue()


def write(web: str, estimates: list[dict]) -> None:
    text = (
        json.dumps(
            {"schema": 1, "estimates": estimates},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    )
    for name, content in (("history.json", text), ("history.csv", as_csv(estimates))):
        path = os.path.join(web, FOLDER, name)
        with open(path + ".tmp", "w", encoding="utf-8", newline="") as f:
            f.write(content)
        os.replace(path + ".tmp", path)


def _load(web: str, name: str):
    with open(os.path.join(web, name), encoding="utf-8") as f:
        return json.load(f)


def published(web: str, ref: str = "HEAD", after: str = "") -> list[dict]:
    """The estimates in the checkout's git log, oldest first; with `after`, only the ones of a later date. The log is
    read to its end: an older run published again (`--publish-run`) may sit above a date the history still lacks.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", web, *args], capture_output=True, text=True, check=True
        ).stdout

    estimates: list[dict] = []
    for commit in git("log", "--format=%H", ref, "--", NOWCAST).split():
        nowcast = json.loads(git("show", f"{commit}:{NOWCAST}"))
        if nowcast["run"]["as_of"] <= after:
            continue
        if not any(e["date"] == nowcast["run"]["as_of"] for e in estimates):
            estimates.append(
                entry(nowcast, json.loads(git("show", f"{commit}:{DRAWS}")))
            )
    return sorted(estimates, key=lambda e: e["date"])


def add(web: str) -> list[dict]:
    """Add the estimate in the checkout, and any that was published since the history's last one, and write both files."""
    path = os.path.join(web, FOLDER, "history.json")
    estimates = (
        _load(web, f"{FOLDER}/history.json")["estimates"]
        if os.path.exists(path)
        else []
    )
    try:
        missed = published(web, after=estimates[-1]["date"] if estimates else "")
    except (
        OSError,
        subprocess.CalledProcessError,
    ):  # not a git checkout, or one without its log
        missed = []
    for e in [*missed, entry(_load(web, NOWCAST), _load(web, DRAWS))]:
        estimates = merge(estimates, e)
    write(web, estimates)
    return estimates


def rebuild(web: str, ref: str = "HEAD") -> list[dict]:
    """The history from every version of the files in the checkout's git log."""
    estimates = published(web, ref)
    write(web, estimates)
    return estimates


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--web", required=True, help="the estimador-web checkout")
    ap.add_argument(
        "--rebuild", action="store_true", help="start over from the checkout's git log"
    )
    ap.add_argument("--ref", default="HEAD", help="with --rebuild, the branch to read")
    args = ap.parse_args()
    estimates = rebuild(args.web, args.ref) if args.rebuild else add(args.web)
    print(
        f"{len(estimates)} estimates, {estimates[0]['date']} to {estimates[-1]['date']}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
