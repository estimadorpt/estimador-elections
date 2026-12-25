"""The projection on a real night: reads the official count as it comes in and writes what the page shows.

    python -m src.election_night.live --state STATE --out OUT --date 2029-10-07 --polls NOWCAST
    python -m src.election_night.live --state STATE --out OUT --rehearse 2019     # see rehearsal.py

STATE is the `state.json` that estimador-data keeps on the night (`collect-data election-night`): every
parish published so far, by name, with the votes of each list. NOWCAST is the website's `nowcast.json`,
or any file with the parties' shares. Each time the count moves, this module writes in OUT:

- `live.json`: the night so far in the shape of the replays (export_web.py), without a result. A moment
  is kept for every `KEPT_SHARE` of the votes or `KEPT_MINUTES`, and the latest always;
- `live-parishes.json`: what each parish gave and its surprise. Where the parishes are drawn is in
  `live-map.json`, which does not change during the night.

What stands between the official count and the model:

- names. The official site gives no codes and its map has 3,259 parishes; `parishes_2026.csv` says which
  of this model's 3,092 each one belongs to. One that was split is taken in when all its parts are in;
- typing errors. A parish whose votes do not add up, or that is further from what was expected of it than
  real results are (`projection.STRANGE`), stays out of the model until it is corrected, and `held` names
  it. The page's count is the official one, so it is in there all the same;
- parishes taken back. The projection is made afresh from the whole count each time, so a parish that is
  withdrawn is simply not in it;
- new lists. The ballot is known before the vote: if no name on it stands for one of the parties, this
  stops and says so (`--list`, `--joint`);
- the law. From midnight before the eve of the vote until the last polls close, at 20:00 in Lisbon,
  nothing that comes from polls may be published, forecasts included (Lei 10/2000, articles 1 and 10).
  Until then `live.json` only says when it opens.

`docs/election_night.md` has the order of things on the night.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .clock import minute
from .export_web import (
    LISTS,
    ON_THE_MAP,
    STOOD_AS,
    moment,
    outcome,
    still_out,
    surprises,
    the_map,
)
from .parishes import (
    CATEGORIES,
    DATA,
    DISTRICTS,
    ELECTIONS,
    INPUTS,
    PAIRS,
    PARTIES,
    K,
    Transition,
    _plain,
    cds_apart,
    column_of,
    district_of,
    largest_other,
    results,
    transition,
    upcoming,
)
from .projection import STRANGE, Night
from .replay import polls_before, seats_by_district, still_to_come

LISBON = ZoneInfo("Europe/Lisbon")
OPENS = "20:00"  # when the last polls close, those of the Azores
OFFICIAL_MAP = os.path.join(INPUTS, "parishes_2026.csv")
KEPT_SHARE, KEPT_MINUTES = 0.01, 10
# If more of the parishes than this look strange, it is the expectation that is wrong, not the typing.
HELD_AT_MOST = 0.02
# In votes, how much the last election says of the largest of the other lists. On the nights since 2015 this
# served Madeira best, the one place where another list is within reach of a seat.
OTHER_WEIGHT = 500
THEN_AT_MOST = 60.0  # seconds that the command run after each write may take
# Seconds without a change after the last parish before the night is over: a correction of Viseu took an hour in 2019.
QUIET = 7200.0
# The nights on the map of 3,092 parishes throughout.
REHEARSALS = [y for _, y in PAIRS if y >= 2019]

# What a coalition's name on the ballot is made of.
ACRONYMS = {"PPD", "PSD", "CDS-PP", "CDS", "PS", "CH", "CHEGA", "IL", "L", "LIVRE", "PCP-PEV", "PCP",
            "PEV", "CDU", "BE", "PAN"}  # fmt: skip

Place = Tuple[str, ...]  # district, municipality, parish


# --- the official map ----------------------------------------------------------------------------


def names_of(year: int) -> pd.DataFrame:
    """The parishes of an election as the official site names them: district, municipality, parish, the
    code used here and the voters on the roll."""
    r = results(year)
    path = os.path.join(DATA, "territory_municipalities_20250918.csv")
    m = pd.read_csv(path, dtype=str)
    m = m.set_index(m.territory_code_numeric.str[:4]).name
    return pd.DataFrame(
        {
            "district": [DISTRICTS[district_of(c)] for c in r.index],
            "municipality": m.reindex(r.index.str[:4]).values,
            "parish": r.name.values,
            "code": r.index,
            "roll": r.registered.astype(int).values,
        }
    )


def official_map() -> pd.DataFrame:
    """The 3,259 parishes of the official site since 2025 (scripts/build_official_map.py)."""
    return pd.read_csv(OFFICIAL_MAP, dtype={"code": str})


class Places:
    """Which of the model's parishes each official one belongs to."""

    def __init__(self, table: pd.DataFrame, codes: Sequence[str]):
        at = {code: i for i, code in enumerate(codes)}
        table = table[table.code.isin(at)]
        self.unit = {self.key(r): at[r["code"]] for r in table.to_dict("records")}
        if len(self.unit) != len(table):
            raise ValueError("two parishes of one municipality have the same name")
        self.rolls = table.roll.values
        self.row = {place: i for i, place in enumerate(self.unit)}
        self.parts = np.bincount(list(self.unit.values()), minlength=len(codes))
        if missing := [codes[i] for i in np.flatnonzero(self.parts == 0)]:
            raise ValueError(f"no official parish for {missing[:5]}")
        self.municipality = [""] * len(codes)
        for code, name in zip(table.code, table.municipality):
            self.municipality[at[code]] = name

    def __len__(self) -> int:
        return len(self.unit)

    @staticmethod
    def key(row: dict) -> Place:
        return tuple(_plain(row[k]) for k in ("district", "municipality", "parish"))


# --- the count at one moment ---------------------------------------------------------------------


@dataclass
class Count:
    """The official count so far, on the model's parishes."""

    votes: np.ndarray  # (parishes, categories)
    roll: np.ndarray
    cds: np.ndarray  # of AD's votes, those of a CDS list of its own
    whole: np.ndarray  # mask: every part of the parish is in, and adds up
    came: np.ndarray  # when the last part of each came in, as text
    others: Dict[str, Dict[str, int]]  # votes of each other list, by constituency
    total: np.ndarray  # votes by category in every parish published
    published: np.ndarray  # mask over the official parishes
    held: List[dict] = field(default_factory=list)  # those kept out, and why
    over: bool = (
        False  # every parish is in, by this map or by the official site's own number
    )


def unmoved(a: Count, b: Count) -> bool:
    """Whether nothing that the projection or the page reads is different. The totals alone do not say:
    a mistyped number of voters put right, or a parish where nobody voted, leaves them as they were.
    """
    read = ("votes", "roll", "cds", "whole", "total", "published")
    return a.others == b.others and all(
        np.array_equal(getattr(a, k), getattr(b, k)) for k in read
    )


def adds_up(row: dict) -> bool:
    said = sum(row["votes"].values()) + row["blank"] + row["null"]
    return said == row["voters"] and 0 < row["voters"] <= row["roll"]


def take_count(state: dict, places: Places, party_of) -> Count:
    """`state.json` on the model's parishes. `party_of` says which party a list stands for, if any."""
    n = len(places.parts)
    c = Count(
        votes=np.zeros((n, K)),
        roll=np.zeros(n),
        cds=np.zeros(n),
        whole=np.zeros(n, bool),
        came=np.full(n, "", dtype="U32"),
        others={},
        total=np.zeros(K),
        published=np.zeros(len(places), bool),
    )
    parts, sound = np.zeros(n, int), np.ones(n, bool)
    for row in state["parishes"]:
        place, votes, cds = places.key(row), np.zeros(K), 0
        for ballot, v in row["votes"].items():
            party = party_of(ballot)
            votes[CATEGORIES.index(party or "OTH")] += v
            if party is None and v:
                here = c.others.setdefault(place[0], {})
                here[ballot] = here.get(ballot, 0) + v
            if party == "AD" and ballot.upper().startswith("CDS"):
                cds += v
        votes[CATEGORIES.index("BN")] = row["blank"] + row["null"]
        c.total += votes
        unit = places.unit.get(place)
        name = f"{row['parish']}, {row['municipality']}"
        if unit is None:
            c.held.append({"parish": name, "why": "name"})
            continue
        c.published[places.row[place]] = True
        parts[unit] += 1
        if not adds_up(row):
            sound[unit] = False
            if row["voters"]:  # with nobody voting it is a boycott, not a mistake
                c.held.append({"parish": name, "why": "sum"})
            continue
        c.votes[unit] += votes
        c.roll[unit] += row["roll"]
        c.cds[unit] += cds
        c.came[unit] = max(c.came[unit], row["first"])
    c.whole = sound & (parts == places.parts)
    # One parish with another name than the map's would otherwise keep the night open for ever.
    total = state.get("parishes_total") or np.inf
    c.over = bool(c.published.all() or len(state["parishes"]) >= total)
    return c


# --- the night -----------------------------------------------------------------------------------


def before_the_vote(t: Transition) -> Transition:
    """The same with nothing known of the second election but the roll. A vote read before its parish is
    published is then not a number, and shows."""
    return replace(
        t,
        votes1=np.full(t.votes1.shape, np.nan),
        registered1=np.array(t.registered1, float),
        cds1=np.zeros(len(t)),
    )


class LiveNight:
    """One night: takes the count each time it moves and keeps what the page is told."""

    def __init__(
        self,
        t: Transition,
        polls: Dict[str, float],
        table: pd.DataFrame,
        seat_map: Dict[str, int],
        date: str,
        *,
        lists: Optional[Dict[str, str]] = None,
        absent: Sequence[str] = (),
        cds_stands: Sequence[str] = (),
        names: Optional[Dict[str, str]] = None,
        draws: int = 4000,
    ):
        """`lists` names the party of a list this code does not know; `absent` are the parties that do not
        stand; `cds_stands` the constituencies where CDS has a list of its own, if that is known.
        """
        self.night = n = Night(before_the_vote(t), polls, absent=absent)
        self.places = Places(table, list(t.codes))
        self.seat_map, self.date, self.draws = seat_map, date, draws
        self.opens = datetime.fromisoformat(f"{date}T{OPENS}").replace(tzinfo=LISBON)
        self.lists, self.absent, self.names = lists or {}, set(absent), names or {}
        self.cds_stands = np.isin(n.district_names, list(cds_stands))
        self.other_before, self.last = largest_other(t.first), outcome(t.first)
        self.exit_poll: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.roll_before = n.t.registered1.copy()
        self.map = the_map(
            n, results(t.first).name.reindex(t.codes), n.p.voters.round()
        )
        self.counted = np.zeros(len(t), bool)
        self.count: Optional[Count] = None
        self.held: List[dict] = []
        self.updated: Optional[str] = None
        self.moments: List[dict] = []
        self.before_the_count()

    def party_of(self, ballot: str) -> Optional[str]:
        return self.lists.get(ballot) or column_of(ballot)

    def before_the_count(self) -> None:
        """What was expected before the first parish: the first moment of the night."""
        m = self._moment(np.zeros(len(self.night.t), bool), self.other_before)
        sizes = still_out(self.places.rolls, np.zeros(len(self.places), bool))
        m = {**m, "at": 0, "parishes": 0, "units": 0, "voters": 0, "sizes": sizes}
        self.moments = [m, *self.moments[1:]]

    def _moment(self, counted: np.ndarray, other: Dict[str, float]) -> dict:
        return moment(
            self.night,
            counted,
            self.seat_map,
            other,
            draws=self.draws,
            exit_poll=self.exit_poll,
            cds=self.cds_stands,
        )

    def missing_parties(self, ballot: Sequence[str]) -> List[str]:
        """The parties that no list on the ballot stands for: a coalition or a name this code does not
        know. To be settled by hand before the vote, or the projection gives them nothing.
        """
        there = {self.party_of(b) for b in ballot} | self.absent
        return [p for p in PARTIES if p not in there]

    def unknown_parts(self, ballot: Sequence[str]) -> List[str]:
        """Lists this code takes for one of the others although a party's own acronym is in their name: AD
        changes its name from the mainland to the islands, and `missing_parties` is content with one.
        """
        inside = lambda b: set(re.split(r"[./+]", b.upper().replace("B.E.", "BE")))
        return [b for b in ballot if self.party_of(b) is None and inside(b) & ACRONYMS]

    def _largest_other(self, c: Count) -> Dict[str, float]:
        """The largest of the other lists' part of their votes, by constituency: the count so far, leaning
        on the last election (`OTHER_WEIGHT` votes, fewer as the constituency fills up).
        """
        out = dict(self.other_before)
        left = still_to_come(self.night, c.whole)
        for code, lean in zip(self.night.district_names, OTHER_WEIGHT * left):
            if here := c.others.get(_plain(DISTRICTS[code])):
                top, whole = max(here.values()), sum(here.values())
                before = self.other_before.get(code, 0.0)
                out[code] = (top + lean * before) / (whole + lean)
        return out

    def take_in(self, state: dict) -> Optional[dict]:
        """The projection for the count as it stands in `state`, or None when it did not move."""
        n, c = self.night, take_count(state, self.places, self.party_of)
        if self.count is not None and unmoved(self.count, c):
            return None
        whole = np.flatnonzero(c.whole)
        n.publish(whole, c.votes[whole], c.roll[whole], c.cds[whole])
        here = np.bincount(n.district_no[whole], c.cds[whole], len(self.cds_stands))
        self.cds_stands |= here > 0
        counted = c.whole.copy()
        if not c.over:  # once everything is in, it is what it is
            odd = whole[n.strange(whole) > STRANGE] if len(whole) else whole
            if len(odd) <= max(3, HELD_AT_MOST * len(whole)):
                counted[odd] = False
                where = self.places.municipality
                c.held += [
                    {"parish": f"{self.map['name'][i]}, {where[i]}", "why": "unlike"}
                    for i in odd
                ]
        # What is still out is weighed by the roll known before the vote: one published with a mistake
        # in it, or since taken back, would go on moving the projection.
        n.t.registered1[~counted] = self.roll_before[~counted]
        self.count, self.held, self.counted = c, c.held, counted
        self.updated = state["read_at"]
        if not counted.any():
            return None
        m = self._moment(counted, self._largest_other(c))
        for k, party in enumerate(LISTS):
            m["parties"][party]["count"] = round(float(c.total[k] / c.total.sum()), 4)
        at = datetime.fromisoformat(self.updated).astimezone(LISBON)
        m.update(
            time=at.strftime("%H:%M"),
            parishes=int(c.published.sum()),
            units=int(counted.sum()),
            voters=int(c.total.sum()),
            sizes=still_out(self.places.rolls, c.published),
        )
        self._keep(m)
        return m

    def _keep(self, new: dict) -> None:
        """Add a moment to the night and thin out the one before it. All are placed by the votes they had
        against today's best guess of how many there will be, so the axis never runs backwards.
        """
        kept = self.moments
        if len(kept) > 2:
            a, b = kept[-2:]
            close = b["counted"] - a["counted"] < KEPT_SHARE
            if close and minute(b["time"]) - minute(a["time"]) < KEPT_MINUTES:
                kept = kept[:-1]
        # A count that shrinks (a parish withdrawn, a total corrected) takes the place of those above it.
        kept = [m for m in kept if m["voters"] < new["voters"]]
        self.moments = [*kept, new]
        whole = (
            self.night.p.voters.sum()
        )  # until there is enough of a count to say better
        if new["counted"] >= KEPT_SHARE:
            whole = new["voters"] / new["counted"]
        for m in self.moments[1:]:
            # Seven decimals tell a single vote: with four, the first small parish landed on the start.
            m["at"] = round(min(1.0, m["voters"] / whole), 7)

    # --- what the page reads ---

    def main_file(self, is_open: bool = True) -> dict:
        file = {
            "election": self.date,
            "previous": ELECTIONS[self.night.t.first],
            "parishes": len(self.places),
            "seats": int(sum(self.seat_map.values())),
            "order": "live",
            "names": self.names,
            "absent": sorted(self.absent),
            "last": self.last,
            "opens": self.opens.isoformat(),
            "updated": self.updated,
            "held": self.held,
            "moments": [],
        }
        if is_open:
            shares = zip(PARTIES, self.night.national.tolist())
            file.update(polls={k: round(v, 4) for k, v in shares}, moments=self.moments)
        return file

    def parishes_file(self) -> dict:
        """The map's figures: tenths of a point, and the place of each parish in the order they came."""
        now = self.moments[-1]["parties"]
        shares = np.array([now[p]["share"] for p in PARTIES])
        largest = np.sort(np.argsort(-shares)[:ON_THE_MAP])
        order = np.full(len(self.counted), len(self.counted))
        which = np.flatnonzero(self.counted)
        if len(which):
            by_time = which[np.argsort(self.count.came[which], kind="stable")]
            order[by_time] = np.arange(len(which))
        figures = surprises(self.night, largest, self.counted)
        return {"updated": self.updated, **figures, "order": order.tolist()}

    def carry_on(self, file: dict, now: datetime) -> bool:
        """Take back the moments of a night already under way, after a restart. A dress rehearsal for the same
        date may have left its file in the folder: it is not of tonight if its time is not.
        """
        if file.get("order") != "live" or file.get("election") != self.date:
            return False
        written = datetime.fromisoformat(file["updated"])
        if not self.opens <= written <= now + timedelta(minutes=5):
            return False
        self.moments = [self.moments[0], *file["moments"][1:]]
        return len(self.moments) > 1


# --- setting up ----------------------------------------------------------------------------------


def polls_from(path: str) -> Dict[str, float]:
    """The parties' national shares: the website's nowcast.json, or {"PS": 29.4, ...}."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if "national" in d:
        return {row["party"]: 100 * row["mean"] for row in d["national"]}
    return {k: float(v) for k, v in d.items()}


def exit_poll_from(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """What the televisions say at 20:00, typed in by hand: {"PS": [29.0, 1.5], ...}, a share and how far
    it may be off (one standard deviation), both in points."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    share, sd = np.full(K, np.nan), np.full(K, np.nan)
    for party, (value, error) in d.items():
        k = CATEGORIES.index(party)
        share[k], sd[k] = value / 100, error / 100
    return share, sd


def seats_from(path: str) -> Dict[str, int]:
    """The seats of each constituency, by its name: {"Lisboa": 48, ...}, without the votes abroad."""
    with open(path, encoding="utf-8") as f:
        d = {_plain(name): int(n) for name, n in json.load(f).items()}
    return {code: d[_plain(name)] for code, name in DISTRICTS.items()}


def joined(
    t: Transition, polls: Dict[str, float], joint: Dict[str, str]
) -> Tuple[Transition, Dict[str, float]]:
    """Parties that now stand together: what one had last time and has in the polls goes to the other."""
    votes, polls = t.votes0.copy(), dict(polls)
    for party, into in joint.items():
        a, b = CATEGORIES.index(party), CATEGORIES.index(into)
        votes[:, b] += votes[:, a]
        votes[:, a] = 0
        polls[into] = polls.get(into, 0) + polls.pop(party, 0)
    return replace(t, votes0=votes), polls


def rehearsal_night(year: int, new_map: bool = False, **how) -> LiveNight:
    """A past election as a live night: what was known on its eve, and nothing of its result."""
    first = next(a for a, b in PAIRS if b == year)
    apart = cds_apart(year)
    stands = apart.groupby(apart.index.map(district_of)).sum()
    return LiveNight(
        transition(first, year),
        polls_before(year),
        official_map() if new_map else names_of(year),
        seats_by_district(year),
        ELECTIONS[year],
        cds_stands=stands[stands > 0].index.tolist(),  # as the ballot says
        names={"AD": STOOD_AS[year]} if year in STOOD_AS else {},
        **how,
    )


def next_night(
    date: str,
    polls: Dict[str, float],
    seat_map: Optional[Dict[str, int]] = None,
    joint: Optional[Dict[str, str]] = None,
    **how,
) -> LiveNight:
    """The next legislative election, on the official map of 2026."""
    t, polls = joined(upcoming(), polls, joint or {})
    seat_map = seat_map or seats_by_district(max(ELECTIONS))
    return LiveNight(
        t, polls, official_map(), seat_map, date, absent=list(joint or {}), **how
    )


# --- the loop ------------------------------------------------------------------------------------


def read(path: str) -> Optional[dict]:
    """A file as it stands; None while there is none, or only part of one."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_whole(folder: str, name: str, data: dict) -> None:
    """Through a temporary name, so that nobody reads half a file."""
    path = os.path.join(folder, name)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(path + ".part", path)


def run_after(command: str, tell=print) -> None:
    """Run what copies the files to where the page reads them. One that hangs is ended with all it started,
    so that an old copy does not land on top of a newer one."""
    how = {"stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE, "text": True}
    started = subprocess.Popen(command, shell=True, start_new_session=True, **how)
    try:
        said = started.communicate(timeout=THEN_AT_MOST)[1]
    except subprocess.TimeoutExpired:
        os.killpg(started.pid, signal.SIGKILL)
        started.communicate()
        tell(f"  '{command}' did not end in {THEN_AT_MOST:g} s; left for next time")
        return
    if started.returncode:
        tell(f"  '{command}' failed: {said.strip()[-300:]}")


def check_places(live: LiveNight, state: str, tell=print) -> None:
    """Say which parishes of the official site are not on this map, from the list that estimador-data
    fetches before the vote (`--places`)."""
    known = read(
        os.path.join(os.path.dirname(os.path.abspath(state)), "territories.json")
    )
    if not known:
        return
    name = {i: (parent, own) for i, parent, _, own in known["places"]}
    unknown = []
    for i, _, kind, parish in known["places"]:
        if kind == 7:
            parent, municipality = name[name[i][0]]
            row = {"district": name[parent][1], "municipality": municipality}
            if live.places.key({**row, "parish": parish}) not in live.places.unit:
                unknown.append(f"{parish}, {municipality}")
    if unknown:
        tell(
            f"{len(unknown)} official parishes are not on the map ({OFFICIAL_MAP}) and will not be "
            f"projected from: {'; '.join(unknown[:10])}"
        )


def follow(
    live: LiveNight,
    state: str,
    out: str,
    *,
    exit_poll: Optional[str] = None,
    every: float = 5.0,
    then: Optional[str] = None,
    once: bool = False,
    tell=print,
    clock: Callable[[], datetime] = lambda: datetime.now(LISBON),
) -> None:
    """Read `state` again and again; write the page's files each time the count moves, then run `then`.
    `exit_poll` is a file that may appear, or change, while this runs."""

    def publish() -> None:
        if live.count is None:  # no count read yet: the file is as old as its writing
            live.updated = clock().isoformat(timespec="seconds")
        if is_open:
            write_whole(out, "live-parishes.json", live.parishes_file())
        write_whole(out, "live.json", live.main_file(is_open))
        if then:
            run_after(then, tell)

    os.makedirs(out, exist_ok=True)
    write_whole(out, "live-map.json", live.map)
    is_open = clock() >= live.opens
    before = read(os.path.join(out, "live.json")) or {}
    if not (is_open and live.carry_on(before, clock())):
        publish()
    if not is_open:
        tell(f"nothing goes on the page before {live.opens:%H:%M of %d %B} in Lisbon")
    read_at, typed, moved, checked = None, None, time.monotonic(), False
    while True:
        if not is_open and clock() >= live.opens:
            is_open = True
            publish()
        if exit_poll and os.path.exists(exit_poll):
            if os.path.getmtime(exit_poll) != typed:
                typed = os.path.getmtime(exit_poll)
                try:
                    live.exit_poll = exit_poll_from(exit_poll)
                except (OSError, ValueError, TypeError, AttributeError) as error:
                    tell(f"{exit_poll} NOT taken, put it right and save again: {error}")
                else:
                    live.before_the_count()
                    live.count, read_at = None, None  # project again with it
                    tell(f"exit poll taken from {exit_poll}")
                    publish()
        now = read(state)
        if now and not checked:
            if (day := now.get("date", live.date)) != live.date:
                raise SystemExit(f"{state} is of the vote of {day}, not of {live.date}")
            if missing := live.missing_parties(now["ballot"]):
                raise SystemExit(
                    f"no list on the ballot stands for {', '.join(missing)}. Say which one does with --list, "
                    f"or --joint if they stand inside another. On the ballot: {', '.join(now['ballot'])}"
                )
            if unknown := live.unknown_parts(now["ballot"]):
                raise SystemExit(
                    f"{', '.join(unknown)} would be counted among the other lists. Say whose votes they "
                    "are with --list NAME=PARTY"
                )
            check_places(live, state, tell)
            checked = True
        if is_open and now and now["read_at"] != read_at and now["parishes"]:
            read_at, start = now["read_at"], time.monotonic()
            if m := live.take_in(now):
                publish()
                moved = time.monotonic()
                p = m["parties"]
                big = sorted(p, key=lambda x: -p[x]["share"])[:3]
                said = ", ".join(
                    f"{x} {100 * p[x]['share']:.1f} ({p[x]['seats']})" for x in big
                )
                tell(
                    f"{m['time']}  {100 * m['counted']:5.1f}%  {m['parishes']} parishes  {said}  "
                    f"held {len(live.held)}  {moved - start:.1f} s"
                )
        over = live.count is not None and live.count.over
        if once or (over and time.monotonic() - moved > QUIET):
            return
        time.sleep(every)


def pairs(said: List[str]) -> Dict[str, str]:
    """["PPD/PSD.IL=AD"] as a dictionary, the right side being one of the parties."""
    out = dict(x.rsplit("=", 1) for x in said)
    if wrong := [v for v in out.values() if v not in PARTIES]:
        raise SystemExit(f"{wrong} is none of {PARTIES}")
    return out


def main(argv: Optional[list] = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--state", required=True, help="state.json of estimador-data")
    a.add_argument("--out", required=True, help="folder for live.json")
    a.add_argument("--date", help="the election's date")
    a.add_argument("--polls", help="nowcast.json of the website, or the shares alone")
    a.add_argument("--seats", help='{"Lisboa": 48, ...}; without it, those of 2025')
    a.add_argument(
        "--exit-poll",
        help='{"PS": [29.0, 1.5], ...}; the file may be written while this runs',
    )
    a.add_argument(
        "--list",
        action="append",
        default=[],
        metavar="NAME=PARTY",
        help="a list on the ballot that this code does not know, e.g. 'PPD/PSD.IL=AD'",
    )
    a.add_argument(
        "--joint",
        action="append",
        default=[],
        metavar="PARTY=PARTY",
        help="a party that stands inside another's list this time, e.g. IL=AD",
    )
    a.add_argument(
        "--rehearse", type=int, choices=REHEARSALS, help="a past election instead"
    )
    a.add_argument("--new-map", action="store_true", help="rehearse on the 2026 map")
    a.add_argument("--every", type=float, default=5.0, help="seconds between looks")
    a.add_argument("--once", action="store_true", help="project what is there and stop")
    a.add_argument("--then", help="command to run after each write, to copy the files")
    a = a.parse_args(argv)
    lists = pairs(a.list)
    if a.rehearse:
        live = rehearsal_night(a.rehearse, a.new_map, lists=lists)
    elif a.date and a.polls:
        seat_map = seats_from(a.seats) if a.seats else None
        polls, joint = polls_from(a.polls), pairs(a.joint)
        live = next_night(a.date, polls, seat_map, joint, lists=lists)
    else:
        raise SystemExit("the next election needs --date and --polls")
    follow(
        live,
        a.state,
        a.out,
        exit_poll=a.exit_poll,
        every=a.every,
        then=a.then,
        once=a.once,
    )


if __name__ == "__main__":
    main()
