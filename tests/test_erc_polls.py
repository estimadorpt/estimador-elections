"""Tests for the ERC poll source (src/data/erc_polls.py), on a small made-up folder."""

import os

import pandas as pd
import pytest

from src.data import dataset as dataset_module
from src.data.erc_polls import (
    PARTIES,
    add_erc_polls,
    erc_only_polls,
    load_erc_legislative_polls,
    load_source_rows,
    match_to_sources,
)

MARKTEST_HEADER = (
    "Pollster,Date,Sample Size,Stratification,Fieldwork Start,Fieldwork End,PS - Partido Socialista,"
    "AD - Aliança Democrática,BE - Bloco de Esquerda,PCP-PEV - Coligação Democrática Unitária,"
    "PAN - Pessoas-Animais-Natureza,L - Livre,Liberal - Iniciativa Liberal,Chega - Chega,"
    "PSD - Partido Social Democrata,CDS-PP - Partido Popular,PAF - PSD/CDS - Portugal à Frente (2015)"
)

# deposit: study fields, then options as (entity, share_of_votes, pollster_estimate)
POLLS = {
    # PSD and CDS apart, a whole estimate, a blank/null line that no family takes
    "2021001": (dict(pollster="aximage", start="2021-03-01", end="2021-03-05", n="800"), [
        ("party:PS", "38", "40"), ("party:PSD", "25", "26"), ("party:CDS", "3", "2"), ("party:CH", "8", "7"),
        ("party:BE", "8", "8"), ("coalition:CDU", "5", "5"), ("party:L", "0.5", ""), ("aggregate:other_blank_null", "12", "12")]),
    # the estimate has no figure for PSD: not whole, so the raw table stays
    "2021002": (dict(pollster="cesop_ucp", start="2021-04-01", end="2021-04-05", n="1000"), [
        ("party:PS", "40", "39"), ("party:PSD", "28", ""), ("party:BE", "9", "8"), ("party:PCP", "4", "4"), ("party:PEV", "1", "1")]),
    "2021003": (dict(pollster="intercampus", start="2021-05-01", end="2021-05-05", n="600", area="mainland"), [
        ("party:PS", "37", ""), ("party:PSD", "27", "")]),
    # marked round 1 by the extraction: kept
    "2022001": (dict(pollster="gfk_metris", start="2022-01-10", end="2022-01-18", n="812", round="1"), [
        ("party:PS", "38", ""), ("party:PSD", "34", "")]),
    # left out: a presidential poll, a district poll, a partial list
    "2021004": (dict(pollster="aximage", start="2021-01-01", end="2021-01-05", n="800", election="presidential"), [("party:PS", "60", "")]),
    "2021005": (dict(pollster="aximage", start="2021-02-01", end="2021-02-05", n="800", constituency="Madeira"), [("party:PS", "60", "")]),
    "2021006": (dict(pollster="aximage", start="2021-06-01", end="2021-06-05", n="800", status="partial_list"), [("party:PS", "60", "")]),
    # a rolling tracker: the second release has 5 new days of 10
    "2024001": (dict(pollster="pitagorica", start="2024-02-01", end="2024-02-10", n="800"), [("party:PS", "30", ""), ("coalition:AD", "33", "")]),
    "2024002": (dict(pollster="pitagorica", start="2024-02-06", end="2024-02-15", n="800"), [("party:PS", "31", ""), ("coalition:AD", "32", "")]),
}


@pytest.fixture
def folder(tmp_path):
    studies, options = [], []
    for deposit, (f, lines) in POLLS.items():
        key = {"deposit": deposit, "study": "S1", "election": f.get("election", "legislative"),
               "round": f.get("round", ""), "constituency": f.get("constituency", ""), "pairing": ""}
        studies.append({**key, "pollster": f["pollster"], "fieldwork_start": f["start"], "fieldwork_end": f["end"],
                        "area": f.get("area", "national"), "sample_n": f["n"], "decided_status": f.get("status", "complete"),
                        "file": "a.pdf", "page": "1", "table": "T1"})
        options += [{**key, "entity": e, "share_of_votes": s, "pollster_estimate": p} for e, s, p in lines]
    pd.DataFrame(studies).to_csv(tmp_path / "studies.csv", index=False)
    pd.DataFrame(options).to_csv(tmp_path / "polls_long.csv", index=False)
    return str(tmp_path)


@pytest.fixture
def marktest(tmp_path):
    rows = [
        # the same poll as 2021001, a day later
        "* Aximage,06/03/2021,800,x,01/03/2021,06/03/2021,40,,8,5,,,,7,26,2,",
        # the same poll as 2022001, dated 9 days late and filed under the barometer
        "ICS/ISCTE/GFK Metris,27/01/2022,812,x,10/01/2022,27/01/2022,38,,,,,,,,34,,",
        # the first tracker release only
        "Pitagórica,10/02/2024,800,x,01/02/2024,10/02/2024,30,33,,,,,,,,,",
        # same dates as 2021002, another pollster
        "Intercampus,05/04/2021,1000,x,01/04/2021,05/04/2021,40,,,,,,,,28,,",
    ]
    path = tmp_path / "marktest.csv"
    path.write_text("\n".join([MARKTEST_HEADER, *rows]) + "\n", encoding="utf-8")
    return str(path)


def by_deposit(polls):
    return polls.set_index("deposit")


def test_only_complete_national_legislative_polls_load(folder):
    polls = load_erc_legislative_polls(folder)
    assert list(polls["deposit"]) == ["2021001", "2021002", "2021003", "2022001", "2024001", "2024002"]
    national = load_erc_legislative_polls(folder, areas=("national",))
    assert set(polls["deposit"]) - set(national["deposit"]) == {"2021003"}


def test_model_format_and_families(folder):
    polls = by_deposit(load_erc_legislative_polls(folder, basis="share_of_votes"))
    first = polls.loc["2021001"]
    assert first["date"] == pd.Timestamp("2021-03-05") and first["pollster"] == "Aximage"
    assert first["AD"] == pytest.approx(0.28)  # PSD + CDS
    assert first["L"] == pytest.approx(0.005)
    assert first["IL"] == 0  # not printed
    assert first[PARTIES].sum() == pytest.approx(0.875)  # blank and null stay outside the families
    assert polls.loc["2021002", "CDU"] == pytest.approx(0.05)  # PCP + PEV
    assert polls.loc["2022001", "pollster"] == "Metris"
    assert set(polls["basis"]) == {"share_of_votes"}


def test_estimate_basis_needs_a_whole_estimate(folder):
    polls = by_deposit(load_erc_legislative_polls(folder))  # the default
    assert polls.loc["2021001", "basis"] == "estimate"  # Livre has none, but is under 2 points
    assert polls.loc["2021001", "PS"] == pytest.approx(0.40)
    assert polls.loc["2021002", "basis"] == "share_of_votes"
    assert polls.loc["2021002", "PS"] == pytest.approx(0.40) and polls.loc["2021002", "AD"] == pytest.approx(0.28)
    with pytest.raises(ValueError, match="basis"):
        load_erc_legislative_polls(folder, basis="raw")


def test_rolling_release_counts_only_new_interviews(folder, marktest):
    polls = by_deposit(load_erc_legislative_polls(folder))
    assert polls.loc["2024001", "sample_size"] == 800
    assert polls.loc["2024002", "sample_size"] == 400 and polls.loc["2024002", "published_sample_size"] == 800
    # still 400 once the release before it is dropped as a duplicate
    assert by_deposit(erc_only_polls(folder, marktest)).loc["2024002", "sample_size"] == 400


def test_polls_the_sources_hold_are_not_added(folder, marktest):
    erc = load_erc_legislative_polls(folder)
    match = match_to_sources(erc, load_source_rows(marktest)).set_index(erc["deposit"])
    assert dict(match["matched_by"]) == {
        "2021001": "dates",  # a day apart, and an asterisk on the name
        "2021002": "", "2021003": "",  # another pollster, another month
        "2022001": "start",  # dated late, but the same n and first day
        "2024001": "dates", "2024002": "",
    }
    assert list(erc_only_polls(folder, marktest)["deposit"]) == ["2021002", "2021003", "2024002"]


def test_wikipedia_polls_are_not_added_twice(folder, marktest, tmp_path):
    feed = pd.DataFrame([{"pollster": "CESOP-U.Católica", "fieldwork_start": "2021-04-01", "fieldwork_end": "2021-04-07",
                          "sample_size": 1000, **{p: 10 for p in PARTIES}}])
    feed.to_csv(tmp_path / "feed.csv", index=False)
    assert list(erc_only_polls(folder, marktest, str(tmp_path / "feed.csv"))["deposit"]) == ["2021003", "2024002"]


def test_unknown_pollster_and_double_counted_family_stop_the_load(folder):
    studies = pd.read_csv(os.path.join(folder, "studies.csv"), dtype=str, keep_default_na=False)
    changed = studies.copy()
    changed.loc[0, "pollster"] = "newhouse"
    changed.to_csv(os.path.join(folder, "studies.csv"), index=False)
    with pytest.raises(ValueError, match="newhouse"):
        load_erc_legislative_polls(folder)
    studies.to_csv(os.path.join(folder, "studies.csv"), index=False)
    options = pd.read_csv(os.path.join(folder, "polls_long.csv"), dtype=str, keep_default_na=False)
    extra = options.iloc[[0]].assign(entity="coalition:AD", share_of_votes="28")
    pd.concat([options, extra]).to_csv(os.path.join(folder, "polls_long.csv"), index=False)
    with pytest.raises(ValueError, match="add up"):
        load_erc_legislative_polls(folder)


def test_added_polls_keep_the_models_columns(folder, marktest):
    polls = pd.DataFrame({"date": [pd.Timestamp("2021-03-06")], "pollster": ["Aximage"], "sample_size": [800],
                          **{p: [0.1] for p in PARTIES}})
    out = add_erc_polls(polls, erc_only_polls(folder, marktest))
    assert list(out.columns) == list(polls.columns)
    assert len(out) == 4 and out["date"].is_monotonic_increasing
    assert out.iloc[1]["pollster"] == "CESOP-U.Católica"


def load_polls(monkeypatch, erc):
    from src.evaluation.backtest import make_dataset

    if erc is None:
        monkeypatch.delenv("ESTIMADOR_ERC_POLLS", raising=False)
    else:
        monkeypatch.setenv("ESTIMADOR_ERC_POLLS", erc)
    return make_dataset("2029-10-07", pd.Timestamp("2026-11-23")).polls_train.reset_index(drop=True)


def test_unset_variable_changes_nothing_and_set_only_adds(folder, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("the ERC source was read without ESTIMADOR_ERC_POLLS")

    with monkeypatch.context() as m:
        m.setattr(dataset_module, "erc_only_polls", never)
        without = load_polls(m, None)
    added = load_polls(monkeypatch, folder)
    assert len(added) > len(without)
    key = ["date", "pollster", "sample_size", *PARTIES]
    merged = added[key].merge(without[key].drop_duplicates(), how="left", indicator=True)
    assert (merged["_merge"] == "left_only").sum() == len(added) - len(without)
