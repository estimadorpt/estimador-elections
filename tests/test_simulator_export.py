"""The seat simulator's data file (src/simulator_export.py)."""

from src.simulator_export import OTHERS, build, dhondt, parish_lists, small_lists


def test_dhondt_names_the_next_list_and_its_margin():
    # 100 000, 80 000, 30 000 for 7 seats: B's third quotient (26 667) takes the last seat;
    # A's fourth (25 000) is next and needs (26 666.7 - 25 000) x 4 = 6 667 more votes, plus one.
    won, last = dhondt({"A": 100000, "B": 80000, "C": 30000}, 7, ["A", "B", "C"])
    assert {p: n for p, n in won.items() if n} == {"A": 3, "B": 3, "C": 1}
    assert last["list"] == "B"
    assert last["runnerUp"] == {"list": "A", "votes": 6667}


def test_dhondt_ties_go_to_the_list_with_fewer_votes():
    # A 60, B 30, 2 seats: A's second quotient (30) ties B's first; Lei 14/79, art. 16.º d).
    won, last = dhondt({"A": 60, "B": 30}, 2, ["A", "B"])
    assert {p: n for p, n in won.items() if n} == {"A": 1, "B": 1}
    assert last["list"] == "B"


def test_build_reproduces_the_2025_parliament_and_its_closest_last_seat():
    data = build()  # raises if the official 2025 seats are not reproduced
    assert len(data["circles"]) == 22
    assert sum(c["seats"] for c in data["circles"]) == 230
    seats = {c["name"]: c["seats"] for c in data["circles"]}
    assert seats["Setúbal"] == 19 and seats["Viana do Castelo"] == 5
    santarem = next(c for c in data["circles"] if c["name"] == "Santarém")
    # PS's 3rd quotient trails AD's 4th by exactly 492 votes x 3; at the tie the law gives the
    # seat to the list with fewer votes, PS, so 492 is enough.
    assert santarem["lastSeat"] == {"list": "AD", "runnerUp": {"list": "PS", "votes": 492}}
    for year in ("2022", "2024"):
        assert abs(sum(data["presets"][year].values()) - 1) < 1e-9


def test_the_small_lists_add_up_to_the_other_lists_and_adn_is_the_largest():
    for year in (2022, 2024, 2025):
        assert sum(small_lists(year).values()) == int(parish_lists(year)[OTHERS].sum())
    small = small_lists(2025)
    assert list(small)[0] == "ADN" and small["ADN"] == 78914
    assert "AD" not in small and "JPP" not in small


def test_the_registered_voters_give_the_official_seat_map():
    data = build()  # raises if they do not
    domestic = [c for c in data["circles"] if not c["fixed"]]
    won, _ = dhondt({c["name"]: c["registered"] for c in domestic}, 226, [c["name"] for c in domestic])
    assert won == {c["name"]: c["seats"] for c in domestic}
    assert all("registered" not in c for c in data["circles"] if c["fixed"])
