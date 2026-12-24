"""The projection fed by the official count, as on a real night (src/election_night/live.py)."""

import json
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from src.election_night import live as L
from src.election_night.export_web import moment
from src.election_night.parishes import CATEGORIES, PARTIES, largest_other, transition
from src.election_night.projection import Night
from src.election_night.rehearsal import OPENS, Site
from src.election_night.replay import polls_before, seats_by_district

SOUTH = ("02", "07", "12")  # Beja, Évora, Portalegre: small enough for a quick test
SEATS = {d: seats_by_district(2025)[d] for d in SOUTH}


@pytest.fixture(scope="module")
def south():
    t = transition(2024, 2025)
    return t.take(np.isin(t.district, SOUTH))


def a_night(t, new_map=False, polls=None, **how):
    table = L.official_map() if new_map else L.names_of(2025)
    polls = polls or polls_before(2025)
    return L.LiveNight(t, polls, table, SEATS, "2025-05-18", draws=1000, **how)


def the_count(new_map=False, wrong=()):
    """Every parish of the south as the official site gives it, in rows of state.json, smallest first."""
    site = Site(2025, new_map=new_map)
    here = site.table[site.table.district.isin(["Beja", "Évora", "Portalegre"])].index
    rows = [
        {
            **site.table.loc[i, ["district", "municipality", "parish"]].to_dict(),
            "first": "2025-05-18T19:05:00+00:00",
            "last": "2025-05-18T19:05:00+00:00",
            "roll": int(site.roll[i]),
            "voters": int(site.voters[i]),
            "blank": int(site.blank[i]),
            "null": int(site.null[i]),
            "boycotts": 0,
            "votes": dict(zip(site.ballots, map(int, site.votes[i]))),
        }
        for i in here
    ]
    return sorted(rows, key=lambda r: r["voters"])


def state(rows, at="19:10"):
    return {
        "read_at": f"2025-05-18T{at}:00+00:00",
        "ballot": list(rows[0]["votes"]) if rows else ["PS"],
        "parishes": rows,
    }


@pytest.fixture(scope="module")
def rows():
    return the_count()


def test_a_live_night_says_what_the_replay_says(south, rows):
    live = a_night(south)
    m = live.take_in(state(rows[:80]))
    n = Night(south, polls_before(2025))
    counted = live.counted
    assert m["units"] == counted.sum() >= 78 and m["parishes"] == 80
    r = moment(n, counted, SEATS, largest_other(2024), draws=1000)
    for party in PARTIES:
        assert m["parties"][party]["share"] == pytest.approx(
            r["parties"][party]["share"], abs=2e-4
        )
        assert m["parties"][party]["seats"] == r["parties"][party]["seats"]


def test_it_knows_nothing_of_the_votes_before_they_are_published(south):
    hidden = replace(south, votes1=np.ones_like(south.votes1))
    a, b = (a_night(t).moments[0]["parties"] for t in (south, hidden))
    assert a == b


def test_with_everything_in_it_is_the_official_result(south, rows):
    live = a_night(south)
    m = live.take_in(state(rows, "23:30"))
    whole = {b: sum(r["votes"][b] for r in rows) for b in rows[0]["votes"]}
    cast = sum(r["voters"] for r in rows)
    ps = m["parties"]["PS"]
    assert (
        ps["share"]
        == ps["count"]
        == ps["low"]
        == pytest.approx(whole["PS"] / cast, abs=1e-4)
    )
    assert (m["counted"], m["at"], m["time"]) == (1, 1, "00:30")
    assert live.held == []


def test_votes_typed_under_the_wrong_list_wait_until_they_are_put_right(south, rows):
    live = a_night(south)
    good = live.take_in(state(rows[:80]))["parties"]
    held = len(live.held)
    big = max(rows[:80], key=lambda r: r["votes"]["PPD/PSD.CDS-PP"] / r["voters"])
    ad = big["votes"]["PPD/PSD.CDS-PP"]
    typed = {**big["votes"], "PPD/PSD.CDS-PP": 0, "ADN": big["votes"]["ADN"] + ad}
    bad = [{**r, "votes": typed} if r is big else r for r in rows[:80]]
    m = live.take_in(state(bad, "19:15"))
    name = f"{big['parish']}, {big['municipality']}"
    assert {"parish": name, "why": "unlike"} in live.held
    assert m["parties"]["AD"]["share"] == pytest.approx(good["AD"]["share"], abs=0.002)
    assert (
        m["parties"]["AD"]["count"] < good["AD"]["count"]
    ), "the official count has the mistake in it"
    again = live.take_in(state(rows[:80], "19:20"))
    assert len(live.held) == held and again["parties"] == good


def test_a_parish_that_does_not_add_up_waits_too(south, rows):
    live = a_night(south)
    bad = [
        {**r, "blank": r["blank"] + 300} if i == 5 else r
        for i, r in enumerate(rows[:60])
    ]
    live.take_in(state(bad))
    assert [h["why"] for h in live.held].count("sum") == 1


def test_a_parish_taken_back_leaves_the_projection(south, rows):
    live = a_night(south)
    live.take_in(state(rows[:60]))
    live.take_in(state(rows[:70], "19:25"))
    before = live.counted.sum()
    m = live.take_in(state(rows[:69], "19:30"))
    assert live.counted.sum() == before - 1 and m["parishes"] == 69
    assert [x["voters"] for x in live.moments] == sorted(
        x["voters"] for x in live.moments
    )
    assert live.take_in(state(rows[:69], "19:35")) is None, "nothing moved"


def test_a_parish_split_since_comes_in_when_all_its_parts_have(south):
    live = a_night(south, new_map=True)
    rows = the_count(new_map=True)
    table = live.places
    split = [r for r in rows if table.parts[table.unit[table.key(r)]] > 1]
    unit = table.unit[table.key(split[0])]
    parts = [r for r in split if table.unit[table.key(r)] == unit]
    rest = [r for r in rows[:40] if r not in split]
    live.take_in(state([*rest, *parts[:-1]]))
    assert not live.count.whole[unit]
    live.take_in(state([*rest, *parts], "19:20"))
    assert live.count.whole[unit]
    assert live.count.votes[unit].sum() == sum(r["voters"] for r in parts)


def test_a_new_coalition_stops_it_until_it_is_told_who_that_is(south):
    ballot = ["PPD/PSD.IL.CDS-PP", "PS", "CH", "L", "PCP-PEV", "B.E.", "PAN", "ADN"]
    assert a_night(south).missing_parties(ballot) == ["AD", "IL"]
    told = a_night(south, lists={"PPD/PSD.IL.CDS-PP": "AD"}, absent=["IL"])
    assert told.missing_parties(ballot) == []


def test_parties_that_stand_together_start_from_what_both_had(south):
    ad, il = (CATEGORIES.index(p) for p in ("AD", "IL"))
    t, polls = L.joined(south, {"AD": 25.0, "IL": 6.0, "PS": 29.0}, {"IL": "AD"})
    assert polls == {"AD": 31.0, "PS": 29.0}
    assert np.allclose(t.votes0[:, ad], south.votes0[:, ad] + south.votes0[:, il])
    assert t.votes0[:, il].sum() == 0 < south.votes0[:, il].sum()
    parties = a_night(t, polls=polls, absent=["IL"]).moments[0]["parties"]
    assert parties["IL"]["share"] < 0.001 and parties["IL"]["seats"] == 0


def test_nothing_from_polls_goes_out_before_the_last_polls_close(south, rows, tmp_path):
    path, out = tmp_path / "state.json", tmp_path / "page"
    path.write_text(json.dumps(state(rows[:60])))
    read = lambda name: json.loads((out / name).read_text())
    at = lambda hour, minute: lambda: datetime(
        2025, 5, 18, hour, minute, tzinfo=L.LISBON
    )
    ways = {"once": True, "tell": lambda said: None}
    L.follow(a_night(south), str(path), str(out), clock=at(19, 59), **ways)
    closed = read("live.json")
    assert closed["opens"] == "2025-05-18T20:00:00+01:00"
    assert closed["moments"] == [] and "polls" not in closed
    assert not (out / "live-parishes.json").exists()
    L.follow(a_night(south), str(path), str(out), clock=at(20, 0), **ways)
    assert [m["at"] == 0 for m in read("live.json")["moments"]] == [True, False]
    assert (out / "live-parishes.json").exists()


def test_the_file_says_its_age_before_the_first_parish_too(south, tmp_path):
    # the page refuses a file without a time, or one written before the polls closed
    nothing, out = str(tmp_path / "state.json"), tmp_path / "page"
    for minute, moments in ((58, 0), (60, 1)):
        now = datetime(2025, 5, 18, 19, tzinfo=L.LISBON) + timedelta(minutes=minute)
        L.follow(
            a_night(south),
            nothing,
            str(out),
            once=True,
            tell=lambda said: None,
            clock=lambda: now,
        )
        file = json.loads((out / "live.json").read_text())
        assert datetime.fromisoformat(file["updated"]) == now
        assert len(file["moments"]) == moments


def test_it_follows_the_file_carries_on_and_takes_an_exit_poll(south, rows, tmp_path):
    path, out = tmp_path / "state.json", tmp_path / "page"
    said = []
    ways = {"exit_poll": str(tmp_path / "exit.json"), "once": True, "tell": said.append}
    read = lambda name: json.loads((out / name).read_text())
    L.follow(a_night(south), str(path), str(out), **ways)
    assert (
        len(read("live.json")["moments"]) == 1
    ), "before the first parish there is the forecast"
    path.write_text(json.dumps(state(rows[:60])))
    L.follow(a_night(south), str(path), str(out), **ways)
    path.write_text(json.dumps(state(rows[:120], "19:40")))
    (tmp_path / "exit.json").write_text(json.dumps({"PS": [40.0, 0.5]}))
    L.follow(a_night(south), str(path), str(out), **ways)
    night, map_, parishes = (read(f"live{x}.json") for x in ("", "-map", "-parishes"))
    assert [m["parishes"] for m in night["moments"]] == [0, 60, 120]
    assert night["order"] == "live" and night["updated"].endswith("19:40:00+00:00")
    assert night["moments"][0]["parties"]["PS"]["share"] > 0.3 > night["polls"]["PS"]
    assert len(parishes["order"]) == len(map_["x"]) == len(south)
    assert sorted(parishes["order"])[: night["moments"][-1]["units"]] == list(
        range(night["moments"][-1]["units"])
    )
    assert any("exit poll" in line for line in said)


def test_the_stand_in_answers_as_the_official_site_does():
    site = Site(2019, mistakes=3, new_map=True)
    country = site.answer("Election/data", {}, OPENS)["mainTerritories"][0]["id"]
    inside = site.answer("Territory/children", {"territoryId": country}, OPENS)
    assert len(inside) == 20 and {x["typeId"] for x in inside} == {5}
    for minute in (OPENS, OPENS + 15, OPENS + 600):
        total, *parts = (
            site.answer("Result/territory", {"territoryId": i}, minute)
            for i in (country, *(x["id"] for x in inside))
        )
        assert total["totalParishesApproved"] == sum(
            p["totalParishesApproved"] for p in parts
        )
        voters = lambda r: r["currentResults"]["totalVoters"]
        assert voters(total) == sum(map(voters, parts))
    assert total["totalParishesApproved"] == total["totalParishes"] == 3259
    counted = total["currentResults"]
    votes = sum(x["votes"] for x in counted["resultsParty"])
    assert (
        votes + counted["blankVotes"] + counted["nullVotes"] == counted["totalVoters"]
    )
