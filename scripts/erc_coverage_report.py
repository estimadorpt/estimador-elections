"""How the ERC's legislative polls compare with the polls the model already uses. No model run.

    python scripts/erc_coverage_report.py --erc <data/polls/erc_extract> --feed <legislative_polls.csv> \
        --listing <erc_extract/inventory/listing.csv> --out docs/erc_polls_coverage_<date>.md

Sources are the raw Marktest list and the frozen Wikipedia feed. "Same poll" is
``match_to_sources``, the rule ``ElectionDataset._load_polls`` applies, so the ERC-only polls
listed here are the ones ESTIMADOR_ERC_POLLS adds. Writes the report and, beside it, a CSV of
every matched poll.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import DATA_DIR  # noqa: E402
from src.data.erc_polls import (  # noqa: E402
    FAMILIES, PARTIES, POLLSTER_NAMES, erc_only_polls, family_shares, load_erc_legislative_polls,
    load_source_rows, match_to_sources, pollster_key,
)

LIMIT_PP = 1.0
STOP_RATE = 0.05
ELECTION_DAYS = ["2009-09-27", "2011-06-05", "2015-10-04", "2019-10-06", "2022-01-30", "2024-03-10", "2025-05-18"]
BASIS_NAME = {"share_of_votes": "share_of_votes", "estimate": "estimate where whole, else share_of_votes"}
COMPANY = [  # deposit listing company -> Marktest-style pollster key
    (r"aximage", "Aximage"), (r"eurosondagem|eursodagem", "Eurosondagem"), (r"intercampus", "Intercampus"),
    (r"pitag", "Pitagórica"), (r"cesop|ucp|cat[oó]lica", "CESOP-U.Católica"), (r"marktest", "Marktest"),
    (r"ics|metris", "ICS/ISCTE/GFK Metris"), (r"consulmark", "Consulmark2"), (r"duplim", "Duplimétrica/IPESPE"),
    (r"multidados", "Multidados"), (r"euroexp", "Euroexpansão"),
]


def pair(erc, sources):
    """One source row per ERC poll and one ERC poll per source row, nearest dates first."""
    candidates = []
    by_key = {k: g for k, g in sources.groupby("pollster_key")}
    matched = match_to_sources(erc, sources)
    for i, key in zip(erc.index, pollster_key(erc["pollster"])):
        if matched.at[i, "source_row"] < 0:
            continue
        poll, group = erc.loc[i], by_key[key]
        gap = np.minimum((group["date"] - poll["date"]).abs().dt.days,
                         (group["fieldwork_end"] - poll["date"]).abs().dt.days.fillna(99))
        start = (group["fieldwork_start"] - poll["fieldwork_start"]).abs().dt.days.fillna(99)
        dn = (group["n"] - poll["published_sample_size"]).abs().fillna(9999)
        ok = (gap <= 3) | ((dn < 1) & (start <= 1))
        for j in group.index[ok]:
            candidates.append((gap[j] + start[j], dn[j], i, j))
    used_erc, used_source, pairs = set(), set(), {}
    for _, _, i, j in sorted(candidates):
        if i not in used_erc and j not in used_source:
            used_erc.add(i), used_source.add(j)
            pairs[i] = j
    return pd.Series(pairs, dtype=int).sort_index(), matched


def differences(shares, sources, pairs):
    """ERC minus source, in points, where both print the family."""
    theirs = sources.loc[pairs.values, PARTIES].astype(float)
    theirs.index = pairs.index
    return shares.loc[pairs.index, PARTIES] - theirs, theirs


def md(table, index=False):
    """A markdown table."""
    if index:
        table = table.reset_index()
    head = "| " + " | ".join(map(str, table.columns)) + " |\n|" + "---|" * len(table.columns) + "\n"
    cells = [[("" if pd.isna(v) else f"{v:.1f}" if isinstance(v, float) else str(v)).replace("|", "/") for v in row]
             for row in table.itertuples(index=False)]
    return head + "\n".join("| " + " | ".join(row) + " |" for row in cells) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--erc", required=True)
    ap.add_argument("--feed", required=True)
    ap.add_argument("--listing", help="the ERC deposit listing, for why a source poll has no ERC match")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    marktest = os.path.join(DATA_DIR, "marktest_polls.csv")
    sources = load_source_rows(marktest, a.feed)
    read = dict(dtype=str, keep_default_na=False)
    options = pd.read_csv(os.path.join(a.erc, "polls_long.csv"), **read)
    studies = pd.read_csv(os.path.join(a.erc, "studies.csv"), **read)
    # a study can hold other elections' polls too: only its national legislative row is ours
    studies = studies[(studies["election"] == "legislative") & (studies["constituency"] == "")].set_index(["deposit", "study"])
    assert studies.index.is_unique
    held_tables = pd.read_csv(os.path.join(a.erc, "held_tables.csv"), **read)
    held_long = pd.read_csv(os.path.join(a.erc, "held_long.csv"), **read)

    erc = load_erc_legislative_polls(a.erc, areas=None)
    by_estimate = load_erc_legislative_polls(a.erc, areas=None, basis="estimate")
    assert (erc[["deposit", "study"]] == by_estimate[["deposit", "study"]]).all().all()
    erc["year"] = erc["deposit"].str[:4]
    index = pd.MultiIndex.from_arrays([erc["deposit"], erc["study"]])
    meta = studies.loc[index].reset_index()
    assert (meta["deposit"] == erc["deposit"]).all() and len(meta) == len(erc)
    erc["round"], erc["estimate_note"], erc["method"] = meta["round"], meta["estimate_note"], meta["undecided_method"]

    pairs, matched = pair(erc, sources)
    erc["source_row"] = pairs.reindex(erc.index).fillna(-1).astype(int)
    erc_only = matched["source_row"] < 0
    second_print = ~erc_only & (erc["source_row"] < 0)
    for areas, mask in ((("national",), erc["area"] == "national"), (None, erc["area"] != "")):
        wired = erc_only_polls(a.erc, marktest, a.feed, areas=areas)
        assert sorted(wired["deposit"] + wired["study"]) == sorted((erc["deposit"] + erc["study"])[erc_only & mask])

    # shares with NaN where the poll does not print the family
    legislative = options[(options["election"] == "legislative") & (options["constituency"] == "")]
    printed = {c: family_shares(legislative, c).groupby(["deposit", "study"]).first().reindex(index).set_axis(erc.index)
               for c in ("share_of_votes", "decided_share", "pollster_estimate")}
    uses = by_estimate["basis"] == "estimate"
    printed["estimate"] = printed["pollster_estimate"].where(uses, printed["share_of_votes"])
    diff = {c: differences(printed[c], sources, pairs) for c in printed}
    worst = {c: diff[c][0].abs().max(axis=1) for c in printed}
    over = {c: worst[c] > LIMIT_PP for c in printed}

    national = erc.loc[pairs.index, "area"] == "national"
    has_estimate = uses.loc[pairs.index]
    out = []
    w = out.append

    def rate(basis, mask):
        n, k = int(mask.sum()), int(over[basis][mask].sum())
        return f"{k} of {n} ({100 * k / n:.1f}%)"

    everyone = pd.Series(True, index=pairs.index)
    record = over["share_of_votes"][national].mean()
    w("# ERC legislative polls against the polls the model uses\n")
    w("> **Afterwards (15 Dec 2026):** the 5% rule below was a stop for this comparison. With these matches seen, the setting was changed to the pollster's estimate where whole, with mainland polls included, and the comparison went ahead. See `erc_polls_comparison_2026-12-15.md`.\n")
    w(f"Sources: the Marktest list ({(sources['source'] == 'marktest').sum()} rows) and the Wikipedia feed "
      f"({(sources['source'] != 'marktest').sum()} rows, to {sources['date'].max().date()}). "
      f"ERC: {len(erc)} national legislative polls with a complete option list, deposits {erc['deposit'].min()} "
      f"to {erc['deposit'].max()}. No model was run.\n")
    w("## The 5% rule\n")
    w(f"On the basis asked for (share_of_votes, polls with a national universe), **{rate('share_of_votes', national)} "
      f"of the matched polls are more than 1 point off in some family. The rule is 5%, so it "
      f"{'is broken and the work stops here' if record > STOP_RATE else 'holds'}.**\n")
    w(md(pd.DataFrame([
        [label, rate(b, national), rate(b, ~national), rate(b, everyone), f"{worst[b].median():.2f}"]
        for label, b in (("share_of_votes (asked for)", "share_of_votes"),
                         ("estimate where whole, else share_of_votes", "estimate"),
                         ("decided_share", "decided_share"))
    ] + [["only polls with a whole estimate, on it", rate("pollster_estimate", national & has_estimate),
          rate("pollster_estimate", ~national & has_estimate), rate("pollster_estimate", has_estimate),
          f"{worst['pollster_estimate'][has_estimate].median():.2f}"],
         ["only polls without one, on share_of_votes", rate("share_of_votes", national & ~has_estimate),
          rate("share_of_votes", ~national & ~has_estimate), rate("share_of_votes", ~has_estimate),
          f"{worst['share_of_votes'][~has_estimate].median():.2f}"]],
        columns=["Basis", "National universe", "Mainland universe", "Both", "Median largest difference"])))

    w("\n## Coverage\n")
    rows = []
    for label, mask in (("national", erc["area"] == "national"), ("mainland", erc["area"] == "mainland"), ("both", erc["area"] != "")):
        rows.append([label, int(mask.sum()), int((mask & (erc["source_row"] >= 0)).sum()), int((mask & second_print).sum()),
                     int((mask & erc_only).sum()), int((mask & (erc["round"] == "1")).sum()),
                     int((mask & erc_only & (erc["round"] == "1")).sum())])
    w(md(pd.DataFrame(rows, columns=["Universe", "ERC polls", "Matched", "Second match to a used row", "ERC-only",
                                     "Marked round 1", "ERC-only and round 1"])))
    off_day = [i for i in pairs.index if abs((sources.at[pairs[i], "date"] - erc.at[i, "date"]).days) > 3]
    if off_day:
        w(f"\n{len(off_day)} matches needed more than the source's date (its fieldwork end, or the same n and first day): "
          + ", ".join(f"{erc.at[i, 'deposit']} ({erc.at[i, 'pollster']}, {erc.at[i, 'date'].date()}, source dated "
                      f"{sources.at[pairs[i], 'date'].date()})" for i in off_day) + ".\n")

    w("\n### ERC-only polls\n")
    only = erc[erc_only].copy()
    w(md(pd.crosstab(only["pollster"], only["year"], margins=True, margins_name="All"), index=True))
    show = only.assign(end=only["date"].dt.date, n=only["published_sample_size"].astype(int),
                       basis=np.where(uses[erc_only], "has an estimate", "raw only"))
    for p in PARTIES:
        show[p] = printed["share_of_votes"].loc[only.index, p].astype(float).round(1)
    w("\n" + md(show[["deposit", "end", "pollster", "area", "n", "basis"] + PARTIES]))

    # why a source row has no ERC poll
    missing = sources[~sources.index.isin(set(pairs.values) | set(matched["source_row"]))].copy()
    held = held_tables[(held_tables["election"] == "legislative") & (held_tables["constituency"] == "")].copy()
    held["key"] = pollster_key(held["pollster"].map(POLLSTER_NAMES).fillna(held["pollster"]))
    held["end"] = pd.to_datetime(held["fieldwork_end"], errors="coerce")
    held["start"] = pd.to_datetime(held["fieldwork_start"], errors="coerce")
    held["n"] = pd.to_numeric(held["sample_n"], errors="coerce")
    published = set(erc["deposit"] + erc["study"])
    held = held[~(held["deposit"] + held["study"]).isin(published)]
    listing = pd.read_csv(a.listing, **read) if a.listing else None
    if listing is not None:
        listing["when"] = pd.to_datetime(listing["deposit_datetime"], errors="coerce")
        listing["key"] = [next((k for rx, k in COMPANY if re.search(rx, c, re.I)), c) for c in listing["company"]]
        last = listing["when"].max()
    reasons = []
    for i, r in missing.iterrows():
        near = held[(held["key"] == r["pollster_key"]) & (
            ((held["end"] - r["date"]).abs().dt.days <= 3) | ((held["end"] - r["fieldwork_end"]).abs().dt.days <= 3)
            | (((held["n"] - r["n"]).abs() < 1) & ((held["start"] - r["fieldwork_start"]).abs().dt.days <= 1)))]
        twin = sources[(sources.index != i) & (sources["pollster_key"] == r["pollster_key"]) & (sources["date"] == r["date"])]
        if str(r["date"].date()) in ELECTION_DAYS and r["n"] > 10000:
            reasons.append(("exit poll (the model drops it too)", ""))
        elif len(near):
            first = near["held_for"].str.split(r"[:(;]", regex=True).str[0].str.strip().value_counts().index[0]
            reasons.append(("deposited, held", f"{', '.join(sorted(near['deposit'].unique()))}: {first}"))
        elif len(twin) and i != min([i, *twin.index]) or (len(twin) and set(twin.index) & set(pairs.values)):
            reasons.append(("a second source row for the same days", ""))
        elif listing is not None and r["date"] > last - pd.Timedelta(days=2):
            reasons.append((f"after the last deposit read ({last.date()})", ""))
        elif listing is not None:
            around = listing[(listing["key"] == r["pollster_key"]) & listing["when"].between(
                r["date"] - pd.Timedelta(days=1), r["date"] + pd.Timedelta(days=21))]
            free = around[~around["deposit_number"].isin(set(erc["deposit"]))]
            if len(free):
                reasons.append(("deposited near that date, no such poll published",
                                "; ".join(f"{d} {t[:60]}" for d, t in zip(free["deposit_number"], free["title"]))))
            else:
                reasons.append(("no deposit found", ""))
        else:
            reasons.append(("not found", ""))
    missing["reason"], missing["detail"] = zip(*reasons)
    w(f"\n### Source polls with no ERC poll: {len(missing)}\n")
    w(md(pd.crosstab(missing["reason"], missing["source"].where(missing["source"] == "marktest", "feed"), margins=True,
                     margins_name="All"), index=True))
    listed = missing[~missing["reason"].str.startswith("exit poll")].sort_values("date")
    w("\n" + md(pd.DataFrame({"date": listed["date"].dt.date, "pollster": listed["pollster"].str.lstrip("* "),
                              "n": listed["n"].astype(int), "source": listed["source"], "reason": listed["reason"],
                              "detail": listed["detail"]})))

    w("\n## Matched polls\n")
    w("### Largest difference by family, in points (ERC minus source)\n")
    rows = []
    for p in PARTIES:
        row = [p]
        for b in ("share_of_votes", "estimate"):
            for mask in (national, ~national):
                d = diff[b][0].loc[mask[mask].index, p].dropna()
                i = d.abs().idxmax()
                row.append(f"{d[i]:+.1f} ({erc.at[i, 'deposit']})")
        one_side = diff["share_of_votes"][0][p].isna()
        ours = printed["share_of_votes"].loc[pairs.index, p]
        theirs = diff["share_of_votes"][1][p]
        row += [int((one_side & (ours >= 1)).sum()), int((one_side & (theirs >= 1)).sum())]
        rows.append(row)
    w(md(pd.DataFrame(rows, columns=["Family", "share_of_votes, national", "share_of_votes, mainland", "estimate rule, national",
                                     "estimate rule, mainland", "Only ERC prints it (1 or more)", "Only the source prints it (1 or more)"])))

    # does some other print in the deposit hold the source's figures?
    held_long = held_long[(held_long["election"] == "legislative") & (held_long["constituency"] == "")]
    prints = {}
    for column in ("share", "share_of_votes", "decided_share"):
        t = held_long.assign(family=held_long["entity"].map(FAMILIES),
                             value=pd.to_numeric(held_long[column], errors="coerce"))
        t = t[t["family"].notna()].groupby(["deposit", "study", "file", "page", "table", "family"])["value"].sum(min_count=1)
        prints[column] = t.unstack("family").reindex(columns=PARTIES)

    def same_elsewhere(i):
        theirs = sources.loc[pairs[i], PARTIES].astype(float)
        for column, t in prints.items():
            try:
                sub = t.loc[(erc.at[i, "deposit"], erc.at[i, "study"])]
            except KeyError:
                continue
            for where, row in sub.iterrows():
                d = (row - theirs).abs()
                if d.notna().sum() >= 4 and d.max() <= LIMIT_PP:
                    return f"held print {where[2]} p{where[1]}" + ("" if column == "share" else f" ({column})")
        return ""

    for label, mask in (("national universe", national), ("mainland universe", ~national)):
        bad = [i for i in pairs.index[mask] if over["share_of_votes"][i] or over["estimate"][i]]
        rows = []
        for i in sorted(bad, key=lambda i: (erc.at[i, "pollster"], erc.at[i, "deposit"])):
            f = diff["share_of_votes"][0].loc[i].abs().idxmax()
            if uses[i] and not over["estimate"][i]:
                why = "the source holds the deposit's own estimate"
            else:
                partly = bool(erc.at[i, "estimate_note"])
                elsewhere = same_elsewhere(i)
                why = (f"the source equals a {elsewhere}" if elsewhere else
                       "the deposit's estimate is incomplete or unclear, so not joined" if partly else
                       "differs from the estimate too" if uses[i] else "no estimate read in the deposit, no print equals the source")
            rows.append([erc.at[i, "deposit"], erc.at[i, "pollster"], erc.at[i, "date"].date(),
                         f"{erc.at[i, 'file']} p{erc.at[i, 'page']} {erc.at[i, 'table']}", f,
                         round(float(printed["share_of_votes"].at[i, f]), 1), round(float(diff["share_of_votes"][1].at[i, f]), 1),
                         round(float(worst["share_of_votes"][i]), 1), round(float(worst["estimate"][i]), 1), why])
        bad = pd.DataFrame(rows, columns=["Deposit", "Pollster", "End", "Table", "Family", "ERC", "Source", "Off (share_of_votes)",
                                          "Off (estimate rule)", "Why"])
        w(f"\n### More than 1 point off, {label}: {int(over['share_of_votes'][mask].sum())} on share_of_votes, "
          f"{int(over['estimate'][mask].sum())} on the estimate rule\n")
        w(md(bad["Why"].str.replace(r"held print .*", "held print of the same deposit", regex=True).value_counts()
             .rename_axis("Why").reset_index(name="Polls")))
        w("\n" + md(bad))

    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out).rstrip() + "\n")
    table = erc.loc[pairs.index, ["deposit", "study", "date", "pollster", "area", "round", "published_sample_size", "file", "page", "table"]].copy()
    table["source"] = sources.loc[pairs.values, "source"].values
    table["source_date"] = sources.loc[pairs.values, "date"].dt.date.values
    table["source_n"] = sources.loc[pairs.values, "n"].values
    table["has_estimate"] = has_estimate.values
    for b in ("share_of_votes", "estimate"):
        table[f"off_{b}"] = worst[b].round(2)
    for p in PARTIES:
        table[f"{p}_votes"] = printed["share_of_votes"].loc[pairs.index, p].round(2)
        table[f"{p}_estimate"] = printed["pollster_estimate"].loc[pairs.index, p].round(2)
        table[f"{p}_source"] = diff["share_of_votes"][1][p]
    table.to_csv(re.sub(r"\.md$", "", a.out) + "_matched.csv", index=False)
    print("\n".join(out[:6]))
    print(f"Wrote {a.out}")
    return 1 if record > STOP_RATE else 0


if __name__ == "__main__":
    sys.exit(main())
