"""Legislative polls read from the ERC's deposits (estimador-data's ``data/polls/erc_extract``).

Every poll published in Portugal is deposited at the ERC. estimador-data reads the deposited PDFs
and publishes one vote table per poll: ``studies.csv`` (one row per poll) and ``polls_long.csv``
(one row per option). This module turns the national legislative polls into the model's poll
format and finds the ones the model's current sources (the Marktest list and the Wikipedia feed)
do not hold.

Nothing here runs unless the environment variable ``ESTIMADOR_ERC_POLLS`` names the folder (see
``ElectionDataset._load_polls``).

**Basis.** ERC publishes the vote as asked, before the pollster distributes the undecided, with
the pollster's own estimate beside it when the deposit prints one. The share of a family can be:

- ``share_of_votes``: the raw answer over parties, other parties, blank and null votes;
- ``estimate``: the pollster's estimate where the deposit prints a whole one, else
  ``share_of_votes``.

``scripts/erc_coverage_report.py`` compares both with the polls the model already uses. The
default is ``estimate``: where a deposit prints an estimate, the Marktest list and Wikipedia hold
it. That was chosen on 15 December 2026 after seeing the matches, so a run with these polls
describes their effect; it is not a test they passed.

**Which polls.** Legislative, no constituency, a complete option list. ``round`` is ignored: the
extraction writes "1" on some campaign polls, a legislative election has one round, and no poll
appears under both. Polls of the mainland only ("Portugal continental") load too, since about half
of the polls in the other sources are mainland ones; ``areas=("national",)`` leaves them out.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src.data.wikipedia_polls import effective_sample_sizes

PARTIES = ["PS", "AD", "CH", "IL", "BE", "CDU", "PAN", "L"]

# ERC option id -> model family. PSD and CDS add up to AD when they ran apart; a list print has
# either the coalition or its members (2015 prints both, since PSD and CDS ran apart in the
# islands). PPM was inside AD only in the 2024 campaign, where no deposit prints it on its own,
# so a separate PPM line is never added.
FAMILIES = {
    "party:PS": "PS",
    "coalition:AD": "AD", "coalition:PAF": "AD", "coalition:PSD_CDS": "AD", "party:PSD": "AD", "party:CDS": "AD",
    "party:CH": "CH",
    "party:IL": "IL",
    "party:BE": "BE",
    "coalition:CDU": "CDU", "party:PCP": "CDU", "party:PEV": "CDU",
    "party:PAN": "PAN",
    "party:L": "L",
}

# ERC pollster id -> the Marktest list's spelling, so a pollster keeps one house effect.
POLLSTER_NAMES = {
    "aximage": "Aximage",
    "cesop_ucp": "CESOP-U.Católica",
    "consulmark2": "Consulmark2",
    "domp": "Domp",
    "duplimetrica": "Duplimétrica/IPESPE",
    "eurosondagem": "Eurosondagem",
    "gfk_metris": "Metris",
    "gtriplo": "GTriplo",
    "ics_iscte": "ICS/ISCTE/GFK Metris",
    "intercampus": "Intercampus",
    "marktest": "Marktest",
    "multidados": "Multidados",
    "pitagorica": "Pitagórica",
}

# Names that are the same pollster for matching: the Marktest list files some GfK Metris fieldwork
# under "Metris" and some under the ICS/ISCTE barometer.
POLLSTER_KEYS = {"Metris": "ICS/ISCTE/GFK Metris"}

BASES = ("share_of_votes", "estimate")
DEFAULT_BASIS = "estimate"
DEFAULT_AREAS = ("national", "mainland")
KEY = ["deposit", "study", "election", "round", "constituency", "pairing"]
MATCH_WINDOW_DAYS = 3
# An estimate stands in for the raw table only as a whole: every family at or above this raw share
# (in points) must have an estimated figure.
ESTIMATE_NEEDED_FROM = 2.0


def pollster_key(name: pd.Series) -> pd.Series:
    """The pollster family a name belongs to, for matching polls across sources."""
    clean = name.astype(str).str.lstrip("* ").str.strip()
    return clean.replace(POLLSTER_KEYS)


def family_shares(options: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per poll, one column per family, in points; NaN where no option of it is printed."""
    table = options.assign(
        family=options["entity"].map(FAMILIES), value=pd.to_numeric(options[column], errors="coerce")
    )
    table = table[table["family"].notna()]
    return table.groupby(KEY + ["family"])["value"].sum(min_count=1).unstack("family").reindex(columns=PARTIES)


def load_erc_legislative_polls(
    folder: str,
    basis: str = DEFAULT_BASIS,
    areas: Optional[Sequence[str]] = DEFAULT_AREAS,
) -> pd.DataFrame:
    """National legislative polls in the model's format.

    Returns date (fieldwork end), pollster, sample_size (effective, as for Wikipedia's polls),
    published_sample_size, fieldwork_start and the eight families in 0-1 (0 where the poll does
    not print the family), then deposit, study, area, basis ('share_of_votes' or 'estimate', what
    the row really uses), file, page and table. ``areas=None`` keeps every universe.
    """
    if basis not in BASES:
        raise ValueError(f"basis must be one of {BASES}, got {basis!r}")
    read = dict(dtype=str, keep_default_na=False)
    studies = pd.read_csv(os.path.join(folder, "studies.csv"), **read)
    options = pd.read_csv(os.path.join(folder, "polls_long.csv"), **read)
    studies = studies[
        (studies["election"] == "legislative")
        & (studies["constituency"] == "")
        & (studies["decided_status"] == "complete")
    ].copy()
    unknown = sorted(set(studies["pollster"]) - set(POLLSTER_NAMES))
    if unknown:
        raise ValueError(f"Pollsters without a name mapping: {unknown}. Add them to POLLSTER_NAMES.")
    if studies.duplicated(["deposit", "study"]).any():
        raise ValueError("A deposit's study has more than one national legislative poll")
    studies["date"] = pd.to_datetime(studies["fieldwork_end"])
    studies["fieldwork_start"] = pd.to_datetime(studies["fieldwork_start"])
    studies["pollster"] = studies["pollster"].map(POLLSTER_NAMES)
    studies["published_sample_size"] = pd.to_numeric(studies["sample_n"])
    # On every poll, before any filter: a rolling release must see the release before it.
    studies = studies.sort_values(["date", "fieldwork_start", "deposit"]).reset_index(drop=True)
    studies["sample_size"] = effective_sample_sizes(
        pd.DataFrame({
            "pollster": studies["pollster"], "sample_size": studies["published_sample_size"],
            "fieldwork_start": studies["fieldwork_start"], "fieldwork_end": studies["date"],
        })
    )

    options = options.merge(studies[KEY], on=KEY)
    index = pd.MultiIndex.from_frame(studies[KEY])
    raw = family_shares(options, "share_of_votes").reindex(index)
    shares, used = raw, np.full(len(studies), "share_of_votes", dtype=object)
    if basis == "estimate":
        estimate = family_shares(options, "pollster_estimate").reindex(index)
        whole = estimate.notna().any(axis=1) & (estimate.notna() | ~(raw >= ESTIMATE_NEEDED_FROM)).all(axis=1)
        shares = estimate.where(whole, raw)
        used = np.where(whole, "estimate", "share_of_votes")
    total = shares.sum(axis=1)
    if (total > 100.5).any() or (total < 50).any():
        wrong = total[(total > 100.5) | (total < 50)]
        raise ValueError(f"Families add up to under 50 or over 100.5 points in: {wrong.round(1).to_dict()}")

    out = studies[["date", "pollster", "sample_size", "published_sample_size", "fieldwork_start"]].copy()
    for party in PARTIES:
        out[party] = shares[party].fillna(0).to_numpy() / 100
    for column in ["deposit", "study", "area", "file", "page", "table"]:
        out[column] = studies[column]
    out["basis"] = used
    if areas is not None:
        out = out[out["area"].isin(list(areas))]
    return out.sort_values(["date", "deposit"]).reset_index(drop=True)


def load_source_rows(marktest_path: str, wikipedia_path: Optional[str] = None) -> pd.DataFrame:
    """Every row of the Marktest list and the Wikipedia feed as published, for matching.

    The raw rows, not the polls the model ends up with: the loader merges tracker waves and drops
    exit polls and one erroneous row, and a poll left out on purpose must not come back through
    the ERC. Columns: source, date, fieldwork_start, fieldwork_end, pollster, n and the families
    in points, NaN where not printed.
    """
    raw = pd.read_csv(marktest_path)

    def day(column):
        return pd.to_datetime(raw[column], format="%d/%m/%Y", errors="coerce")

    def number(column):
        return pd.to_numeric(raw[column], errors="coerce")

    marktest = pd.DataFrame({
        "source": "marktest", "date": day("Date"), "fieldwork_start": day("Fieldwork Start"),
        "fieldwork_end": day("Fieldwork End"), "pollster": raw["Pollster"], "n": number("Sample Size"),
        "PS": number("PS - Partido Socialista"),
        "CH": number("Chega - Chega"),
        "IL": number("Liberal - Iniciativa Liberal"),
        "BE": number("BE - Bloco de Esquerda"),
        "CDU": number("PCP-PEV - Coligação Democrática Unitária"),
        "PAN": number("PAN - Pessoas-Animais-Natureza"),
        "L": number("L - Livre"),
    })
    members = pd.concat(
        [number(c) for c in ("PSD - Partido Social Democrata", "CDS-PP - Partido Popular",
                             "PAF - PSD/CDS - Portugal à Frente (2015)")], axis=1)
    marktest["AD"] = number("AD - Aliança Democrática").fillna(members.sum(axis=1, min_count=1))
    frames = [marktest]
    if wikipedia_path and os.path.exists(wikipedia_path):
        feed = pd.read_csv(wikipedia_path, parse_dates=["fieldwork_start", "fieldwork_end"])
        frames.append(pd.DataFrame({
            "source": feed["source"].fillna("wikipedia") if "source" in feed else "wikipedia",
            "date": feed["fieldwork_end"], "fieldwork_start": feed["fieldwork_start"],
            "fieldwork_end": feed["fieldwork_end"], "pollster": feed["pollster"], "n": feed["sample_size"],
            **{p: feed[p] for p in PARTIES},
        }))
    rows = pd.concat(frames, ignore_index=True)
    rows["pollster_key"] = pollster_key(rows["pollster"])
    return rows


def match_to_sources(erc: pd.DataFrame, sources: pd.DataFrame, window_days: int = MATCH_WINDOW_DAYS) -> pd.DataFrame:
    """For each ERC poll, the source row that is the same poll.

    Same poll: same pollster family and either

    - ``dates``: the ERC fieldwork end within ``window_days`` of the source's date or fieldwork end;
    - ``start``: the same published n and a fieldwork start at most a day apart. The Marktest list
      dates a few polls by their first day or by publication, up to 9 days off.

    Returns, on ``erc``'s index, ``source_row`` (index in ``sources``, -1 when none) and
    ``matched_by`` ('dates', 'start' or ''). When several rows qualify the nearest date wins, then
    the nearest n.
    """
    by_key = {k: g for k, g in sources.groupby("pollster_key")}
    rows, how = [], []
    for key, poll in zip(pollster_key(erc["pollster"]), erc.itertuples()):
        group = by_key.get(key)
        found, rule = -1, ""
        if group is not None:
            gap = pd.concat([(group["date"] - poll.date).abs().dt.days,
                             (group["fieldwork_end"] - poll.date).abs().dt.days], axis=1).min(axis=1)
            dn = (group["n"] - poll.published_sample_size).abs()
            start_gap = (group["fieldwork_start"] - poll.fieldwork_start).abs().dt.days
            for name, mask in (("dates", gap <= window_days), ("start", (dn < 1) & (start_gap <= 1))):
                if mask.any():
                    order = pd.DataFrame({"gap": gap[mask], "dn": dn[mask]}).sort_values(["gap", "dn"])
                    found, rule = order.index[0], name
                    break
        rows.append(found)
        how.append(rule)
    return pd.DataFrame({"source_row": rows, "matched_by": how}, index=erc.index)


def erc_only_polls(
    folder: str,
    marktest_path: str,
    wikipedia_path: Optional[str] = None,
    basis: str = DEFAULT_BASIS,
    areas: Optional[Sequence[str]] = DEFAULT_AREAS,
) -> pd.DataFrame:
    """The ERC polls that neither the Marktest list nor the Wikipedia feed holds."""
    erc = load_erc_legislative_polls(folder, basis=basis, areas=areas)
    match = match_to_sources(erc, load_source_rows(marktest_path, wikipedia_path))
    return erc[match["source_row"] < 0].reset_index(drop=True)


def add_erc_polls(polls: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    """Append ERC-only polls to the model's polls, keeping the model's columns."""
    extra = added.copy()
    for column in polls.columns:
        if column not in extra.columns:
            extra[column] = 0.0
    print(
        f"ERC polls: {len(added)} added that the other sources do not hold"
        + (f" ({added['date'].min().date()} to {added['date'].max().date()})." if len(added) else ".")
    )
    if added.empty:
        return polls
    return pd.concat([polls, extra[list(polls.columns)]], ignore_index=True).sort_values("date").reset_index(drop=True)
