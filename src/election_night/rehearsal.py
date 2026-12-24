"""A results site to rehearse with: it answers as the official one does while a past night is counted again.

    python -m src.election_night.rehearsal --night 2019 --speed 10 --port 8019

and, in two more terminals (the first in estimador-data):

    collect-data election-night http://localhost:8019 --name rehearsal --output /tmp/night
    python -m src.election_night.live --state /tmp/night/rehearsal/state.json --out /tmp/night/page --rehearse 2019

It is 20:00 when the site opens, and ten minutes go by in each one at `--speed 10`; its answers carry the
night's own time, as the official ones do. The parishes of 2019 come in when they did (clock.py), those of
other nights in the simulated order (replay.order, `size`) at the pace of 2019. `--mistakes` enters that many
parishes with AD's votes under another list and corrects them an hour later, as happened in Viseu that night.
`--new-map` serves the 3,259 parishes of 2026, each merged parish's votes shared out among its parts by
their voters.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import clock
from .export_web import round_to
from .live import LISBON, REHEARSALS, names_of, official_map
from .parishes import _NOT_LISTS, ELECTIONS, _lists, column_of
from .replay import night, order

COUNTRY, ORGAN = 1, 9
OPENS = 20 * 60  # minutes since midnight
CORRECTED_AFTER = 60  # minutes


def arrivals(year: int) -> pd.DataFrame:
    """Parish code, minute and +1 for coming in, -1 for being taken back."""
    if year == clock.NIGHT:
        return clock.arrivals()[["code", "minute", "in"]]
    n = night(year)
    sequence = order(n, "size")
    paced = night(clock.NIGHT)
    share = lambda t: float(
        paced.p.cast1[clock.counted_by(paced.t.codes, t)].sum() / paced.p.cast1.sum()
    )
    pace = [(share(t), clock.minute(t)) for t in clock.times()]
    done = np.cumsum(n.p.cast1[sequence]) / n.p.cast1.sum()
    minute = [next(m for s, m in pace if s >= min(d, pace[-1][0])) for d in done]
    return pd.DataFrame({"code": n.t.codes[sequence], "minute": minute, "in": 1})


class Site:
    """The country's places, and what each says at any minute of the night."""

    def __init__(self, year: int, mistakes: int = 0, new_map: bool = False):
        d = _lists(year)
        self.year = year
        self.ballots = [c for c in d.columns if c not in _NOT_LISTS]
        whole = lambda x: pd.to_numeric(x, errors="coerce").fillna(0).astype(int)
        columns = ["number_voters", "blank_votes", "null_votes", "subscribed_voters"]
        numbers = d[self.ballots + columns].apply(whole)
        table = names_of(year)
        if new_map:
            table = official_map()
            table = table[table.code.isin(d.index)].reset_index(drop=True)
            numbers = self._shared_out(numbers, table)
        else:
            numbers = numbers.loc[table.code].reset_index(drop=True)
        self.table, self.votes = table, numbers[self.ballots].values
        self.voters, self.blank, self.null, self.roll = numbers[columns].values.T
        came = arrivals(year).merge(
            table.reset_index()[["index", "code"]], on="code", how="inner"
        )
        self.moves = came.sort_values("minute", kind="stable")
        self._mistakes(mistakes)
        # The places' ids: the country, its districts, their municipalities, their parishes.
        self.inside: Dict[int, List[Tuple[int, int, str]]] = {COUNTRY: []}
        self.members: Dict[int, np.ndarray] = {COUNTRY: np.arange(len(table))}
        self.kind = {COUNTRY: 201}
        for district, here in table.groupby("district", sort=False):
            top = self._place(COUNTRY, 5, district, here.index)
            for name, rows in here.groupby("municipality", sort=False):
                middle = self._place(top, 6, name, rows.index)
                for i in rows.index:
                    self._place(middle, 7, table.parish[i], [i])

    @staticmethod
    def _shared_out(numbers: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
        """The old parishes' numbers on the new map: whole votes, by the parts' voters."""
        out = np.zeros((len(table), numbers.shape[1]), int)
        for code, rows in table.groupby("code").roll:
            for k, total in enumerate(numbers.loc[code].values):
                out[rows.index, k] = round_to(int(total), rows.values) if total else 0
        new = pd.DataFrame(out, columns=numbers.columns)
        lists = [c for c in numbers.columns[:-4]]
        new["number_voters"] = new[[*lists, "blank_votes", "null_votes"]].sum(axis=1)
        new["subscribed_voters"] = new[["subscribed_voters", "number_voters"]].max(
            axis=1
        )
        return new

    def _place(self, inside: int, kind: int, name: str, members) -> int:
        place = len(self.kind) + 1
        self.kind[place], self.inside[place] = kind, []
        self.members[place] = np.asarray(members)
        self.inside[inside].append((place, kind, name))
        return place

    def _mistakes(self, n: int) -> None:
        """Parishes whose AD votes are entered under another list, and the minute they are put right."""
        self.wrong: Dict[int, int] = {}
        if not n:
            return
        first = self.moves[self.moves["in"] > 0].groupby("index").minute.min()
        r = np.random.default_rng(3)
        early = first[(first <= OPENS + 50) & (self.voters[first.index] > 200)].index
        for i in r.choice(early, n, replace=False):
            self.wrong[int(i)] = int(first[i]) + CORRECTED_AFTER
        ad = [k for k, b in enumerate(self.ballots) if column_of(b) == "AD"]
        self.misread = self.votes.copy()
        other = next(k for k, b in enumerate(self.ballots) if column_of(b) is None)
        for i in self.wrong:
            self.misread[i, other] += self.misread[i, ad].sum()
            self.misread[i, ad] = 0

    def counted(self, minute: float) -> np.ndarray:
        """Mask of the parishes published at that minute."""
        now = self.moves[self.moves.minute <= minute]
        out = np.zeros(len(self.table), int)
        np.add.at(out, now["index"].values, now["in"].values)
        return out > 0

    def result(self, place: int, minute: float) -> dict:
        here = self.members[place]
        counted = here[self.counted(minute)[here]]
        votes = self.votes[counted].sum(0)
        for i, until in self.wrong.items():
            if minute < until and i in counted:
                votes = votes + self.misread[i] - self.votes[i]
        add = lambda x: int(x[counted].sum())
        return {
            "territoryId": place,
            "territoryTypeId": self.kind[place],
            "totalParishes": len(here),
            "totalParishesApproved": len(counted),
            "currentResults": {
                "votingState": "Published" if len(counted) else "NotAvailable",
                "totalBoycotts": 0,
                "subscribedVoters": add(self.roll),
                "blankVotes": add(self.blank),
                "nullVotes": add(self.null),
                "totalVoters": add(self.voters),
                "resultsParty": [
                    {"id": k, "typeId": 1, "acronym": b, "votes": int(v)}
                    for k, (b, v) in enumerate(zip(self.ballots, votes))
                ],
            },
            "previousResults": None,
        }

    def answer(self, question: str, which: dict, minute: float):
        """What the official service answers to one of the questions the reader asks."""
        place = which.get("territoryId")
        if question == "Election/data":
            return {
                "description": f"Assembleia da República {self.year}",
                "date": f"{ELECTIONS[self.year]}T00:00:00",
                "organs": [{"id": ORGAN, "key": "AR"}],
                "mainTerritories": [{"id": COUNTRY, "typeId": 201}],
            }
        if question == "VotingOptions/votingOptions":
            return [{"id": k, "name": b} for k, b in enumerate(self.ballots)]
        if question == "Territory/children":
            return [
                {
                    "id": i,
                    "parentId": place,
                    "typeId": kind,
                    "descriptionShort": name,
                    "final": kind == 7,
                }
                for i, kind, name in self.inside[place]
            ]
        if question == "Result/territory":
            return self.result(place, minute)
        raise KeyError(question)


def serve(site: Site, speed: float, port: int) -> ThreadingHTTPServer:
    """The site on this machine; `.minute()` of the server says what time it is there."""
    opened = time.monotonic()
    minute = lambda: OPENS + (time.monotonic() - opened) / 60 * speed

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, value) -> None:
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/app-settings.json":
                self._send(200, {"electionId": site.year})
            else:
                self._send(404, {"isSuccess": False})

        def do_POST(self) -> None:
            which = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            question = self.path.removeprefix("/service/api/")
            midnight = datetime.fromisoformat(ELECTIONS[site.year])
            at = midnight.replace(tzinfo=LISBON) + timedelta(minutes=minute())
            try:
                data = site.answer(question, which, minute())
            except KeyError:
                self._send(404, {"isSuccess": False})
                return
            sent = {"serverDate": at.isoformat()}
            self._send(200, {"data": data, "isSuccess": True, "sysDate": sent})

        def log_message(self, *a) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.minute = minute
    return server


def main(argv: Optional[list] = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--night", type=int, default=clock.NIGHT, choices=REHEARSALS)
    a.add_argument("--speed", type=float, default=10.0)
    a.add_argument("--port", type=int, default=8019)
    a.add_argument("--mistakes", type=int, default=0)
    a.add_argument("--new-map", action="store_true")
    a = a.parse_args(argv)
    site = Site(a.night, a.mistakes, a.new_map)
    server = serve(site, a.speed, a.port)
    for i in site.wrong:
        print(f"wrong until {site.wrong[i] - OPENS} minutes in: {site.table.parish[i]}")
    print(f"{a.night} again at http://localhost:{a.port}, {a.speed:g} times as fast")
    server.serve_forever()


if __name__ == "__main__":
    main()
