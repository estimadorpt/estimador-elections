"""The surveys' tables of today's vote by the vote in the last election.

One long CSV, a line per printed figure:

    table_id,house,fieldwork_end,interviews,group,group_n,answer,percent

`group` is the earlier vote and `answer` today's, both in the names of `CATEGORIES`; undecided people
are answer `UND` and are left out of the shares. `interviews` is the table's own count of new
interviews (a rolling poll's release brings only its new ones); `group_n` is the group's size when
the report prints it, else empty.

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

COLUMNS = ("table_id", "house", "fieldwork_end", "interviews", "group", "group_n", "answer", "percent")
UNDECIDED = "UND"
DESIGN_EFFECT = 1.5  # weighting and quotas: an interview counts for two thirds of one
ABSTAINERS_IN_SAMPLE = 0.18  # of a sample's groups, when the report prints no sizes


class Table(NamedTuple):
    survey: Survey
    fieldwork_end: str
    interviews: float


def read_tables(path: str, previous_shares: Dict[str, float]) -> List[Table]:
    """Every table of the file. `previous_shares` (the last result, OBN included) sizes the groups
    of a report that does not print them."""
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
    return [_table(table_id, rows, previous_shares) for table_id, rows in lines.items()]


def _table(table_id: str, rows: List[dict], previous: Dict[str, float]) -> Table:
    def one(column):
        values = {r[column] for r in rows}
        if len(values) != 1:
            raise ValueError(f"{table_id}: more than one {column}")
        return values.pop()

    house, end, interviews = one("house"), one("fieldwork_end"), float(one("interviews"))
    date.fromisoformat(end)
    groups = list(dict.fromkeys(r["group"] for r in rows))
    unknown = {r["group"] for r in rows} - set(CATEGORIES)
    unknown |= {r["answer"] for r in rows} - set(CATEGORIES) - {UNDECIDED}
    if unknown:
        raise ValueError(f"{table_id}: unknown names {', '.join(sorted(unknown))}")
    share = {g: np.zeros(len(CATEGORIES)) for g in groups}
    total, printed = dict.fromkeys(groups, 0.0), {}
    for r in rows:
        value = float(r["percent"])
        if not 0 <= value <= 100:
            raise ValueError(f"{table_id}: {value} is not a percentage")
        total[r["group"]] += value
        if r["answer"] != UNDECIDED:
            share[r["group"]][CATEGORIES.index(r["answer"])] += value
        if r["group_n"]:
            printed[r["group"]] = float(r["group_n"])
    off = [g for g in groups if abs(total[g] - 100) > 3]
    if off:
        raise ValueError(f"{table_id}: {', '.join(off)} does not add up to 100")
    if len(printed) == len(groups):
        size = np.array([printed[g] for g in groups])
    else:
        size = np.array([ABSTAINERS_IN_SAMPLE if g == ABSTAINED else previous[g] for g in groups])
        size = size / size.sum() * interviews
    counts = np.array([share[g] / total[g] for g in groups]) * size[:, None] / DESIGN_EFFECT
    keep = np.arange(len(CATEGORIES))
    identity = np.eye(len(CATEGORIES))
    if not counts[:, CATEGORIES.index(ABSTAINED)].any():
        keep = keep[:-1]  # the table is of people who gave a vote
    survey = Survey(
        name=table_id,
        house=house,
        counts=counts[:, keep],
        groups=identity[[CATEGORIES.index(g) for g in groups]],
        answers=identity[keep],
    )
    return Table(survey, end, interviews)
