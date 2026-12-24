"""The surveys' tables of today's vote by the vote in the last election.

One long CSV, a line per printed figure:

    table_id,house,fieldwork_start,fieldwork_end,group,group_n,answer,percent

`group` is the earlier vote and `answer` today's, both in the names of `CATEGORIES`; undecided people
are answer `UND`. They and those who would not vote are left out of the shares. `group_n` is how many people the group's shares are of,
as printed or worked out from the table's own total column; a rolling poll's release brings only its new
interviews.

The file comes from the breakdowns read from the reports deposited with ERC. They are not published,
so the file lives in estimador-data, which is private, and must never be committed here.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date
from typing import Dict, List, NamedTuple

import numpy as np

from . import ABSTAINED, CATEGORIES
from .model import Survey

COLUMNS = ("table_id", "house", "fieldwork_start", "fieldwork_end", "group", "group_n", "answer", "percent")
UNDECIDED = "UND"
DESIGN_EFFECT = 1.5  # weighting and quotas: an interview counts for two thirds of one


class Table(NamedTuple):
    survey: Survey
    fieldwork_start: str
    fieldwork_end: str
    people: Dict[str, float]  # by group

    @property
    def middle(self) -> str:
        """The day the answers are read against."""
        start, end = date.fromisoformat(self.fieldwork_start), date.fromisoformat(self.fieldwork_end)
        return (start + (end - start) // 2).isoformat()


def read_tables(path: str) -> List[Table]:
    """Every table of the file."""
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: no column {', '.join(missing)}")
        lines = defaultdict(list)
        for row in reader:
            lines[row["table_id"]].append(row)
    if not lines:
        raise ValueError(f"{path}: no tables")
    return [_table(table_id, rows) for table_id, rows in lines.items()]


def _table(table_id: str, rows: List[dict]) -> Table:
    def one(column, of=rows):
        values = {r[column] for r in of}
        if len(values) != 1:
            raise ValueError(f"{table_id}: more than one {column}")
        return values.pop()

    house, start, end = one("house"), one("fieldwork_start"), one("fieldwork_end")
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError(f"{table_id}: the fieldwork ends before it starts")
    groups = list(dict.fromkeys(r["group"] for r in rows))
    unknown = {r["group"] for r in rows} - set(CATEGORIES)
    unknown |= {r["answer"] for r in rows} - set(CATEGORIES) - {UNDECIDED}
    if unknown:
        raise ValueError(f"{table_id}: unknown names {', '.join(sorted(unknown))}")
    share = {g: np.zeros(len(CATEGORIES)) for g in groups}
    total = dict.fromkeys(groups, 0.0)
    if len({(r["group"], r["answer"]) for r in rows}) < len(rows):
        raise ValueError(f"{table_id}: a figure is there twice")
    for r in rows:
        value = float(r["percent"])
        if not 0 <= value <= 100:
            raise ValueError(f"{table_id}: {value} is not a percentage")
        total[r["group"]] += value
        if r["answer"] not in (UNDECIDED, ABSTAINED):
            share[r["group"]][CATEGORIES.index(r["answer"])] += value
    off = [g for g in groups if abs(total[g] - 100) > 3]
    if off:
        raise ValueError(f"{table_id}: {', '.join(off)} does not add up to 100")
    people = {g: float(one("group_n", [r for r in rows if r["group"] == g]) or 0) for g in groups}
    unsized = [g for g in groups if not people[g] > 0]
    if unsized:
        raise ValueError(f"{table_id}: no size for {', '.join(unsized)}")
    size = np.array([people[g] for g in groups])
    counts = np.array([share[g] / total[g] for g in groups]) * size[:, None] / DESIGN_EFFECT
    identity = np.eye(len(CATEGORIES))
    voted = CATEGORIES.index(ABSTAINED)  # the last answer, which no table keeps
    survey = Survey(
        name=table_id,
        house=house,
        counts=counts[:, :voted],
        groups=identity[[CATEGORIES.index(g) for g in groups]],
        answers=identity[:voted],
    )
    return Table(survey, start, end, people)
