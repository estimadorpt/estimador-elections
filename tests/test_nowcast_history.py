"""The published estimates: what the page printed, one per date, with nothing lost in between. All figures made up."""

import csv
import json
import os
import subprocess

import pytest

from src.nowcast_history import (
    COLUMNS,
    DRAWS,
    FOLDER,
    NOWCAST,
    add,
    as_csv,
    entry,
    merge,
    rebuild,
    to_total,
)

SHARES = {"PS": 0.4011, "CH": 0.3512, "AD": 0.2477}


def _nowcast(date: str, shares=SHARES, rule: str = "") -> dict:
    national = [
        {"party": p, "mean": v, "lo90": v - 0.05, "hi90": v + 0.05}
        for p, v in shares.items()
    ]
    return {
        "run": {
            "id": f"run-{date}",
            "as_of": date,
            "last_poll": date,
            "polls_since_previous": 12,
            **({"house_reference": rule} if rule else {}),
        },
        "national": national,
    }


def _draws() -> list[dict]:
    """PS leads in two of the four draws that count, ties in one, trails in one; the 2019 pattern is left out."""
    seats = [
        (100, 70, 60, "S_2024"),
        (99, 72, 59, "S_2025"),
        (85, 85, 60, "S_2024"),
        (80, 90, 60, "S_2025"),
    ]
    return [
        *(
            {"PS": a, "CH": b, "AD": c, "diaspora_scenario_applied": s}
            for a, b, c, s in seats
        ),
        {"PS": 0, "CH": 230, "AD": 0, "diaspora_scenario_applied": "S_2019"},
    ]


def _put(web, date: str, shares=SHARES) -> None:
    for name, content in ((NOWCAST, _nowcast(date, shares)), (DRAWS, _draws())):
        path = os.path.join(web, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(content, f)


def _commit(web, date: str, shares=SHARES) -> None:
    _put(web, date, shares)
    git = [
        "git",
        "-C",
        str(web),
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.org",
        "-c",
        "commit.gpgsign=false",
    ]
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", date], check=True)


@pytest.fixture
def checkout(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return tmp_path


def test_a_row_is_what_the_page_printed():
    e = entry(_nowcast("2030-01-02"), _draws())
    assert {p: r["seats"][0] for p, r in e["parties"].items()} == {
        "PS": 91,
        "CH": 79,
        "AD": 60,
    }
    assert {p: r["most_seats"] for p, r in e["parties"].items()} == {
        "PS": 0.5,
        "CH": 0.25,
        "AD": 0.0,
    }
    assert e["parties"]["PS"]["votes"] == [40.1, 35.1, 45.1]
    assert sum(r["votes"][0] for r in e["parties"].values()) == pytest.approx(100)


def test_whole_numbers_fill_the_total():
    assert to_total([1.5, 1.5, 1.0], 4) == [2, 1, 1]


def test_one_estimate_per_date_the_last_one_stays():
    first, again, later = (
        {"date": "2030-01-02", "n": 1},
        {"date": "2030-01-02", "n": 2},
        {"date": "2030-01-05", "n": 3},
    )
    assert merge(merge([later], first), again) == [again, later]


def test_the_exporter_adds_an_estimate_and_what_was_published_since(checkout):
    _commit(checkout, "2030-01-02")
    rebuild(str(checkout))
    _commit(checkout, "2030-01-05")
    _commit(checkout, "2030-01-09")
    _put(checkout, "2030-01-12")
    assert [e["date"] for e in add(str(checkout))] == [
        "2030-01-02",
        "2030-01-05",
        "2030-01-09",
        "2030-01-12",
    ]


def test_an_older_run_published_again_does_not_hide_a_date_the_history_lacks(checkout):
    _commit(checkout, "2030-01-02")
    rebuild(str(checkout))
    _commit(checkout, "2030-01-05")  # its history file failed that day
    _commit(checkout, "2030-01-02")  # then somebody went back to the earlier run
    _put(checkout, "2030-01-09")
    assert [e["date"] for e in add(str(checkout))] == [
        "2030-01-02",
        "2030-01-05",
        "2030-01-09",
    ]


def test_with_no_history_yet_it_starts_from_the_log(checkout):
    _commit(checkout, "2030-01-02")
    _commit(checkout, "2030-01-02", {"PS": 0.5, "CH": 0.3, "AD": 0.2})
    _put(checkout, "2030-01-05")
    estimates = add(str(checkout))
    assert [e["date"] for e in estimates] == ["2030-01-02", "2030-01-05"]
    assert estimates[0]["parties"]["PS"]["votes"][0] == 50.0


def test_outside_git_only_the_new_one_is_added(tmp_path):
    _put(tmp_path, "2030-01-02")
    assert len(add(str(tmp_path))) == 1


def test_the_csv_has_a_line_per_date_and_party(tmp_path):
    _put(tmp_path, "2030-01-02")
    add(str(tmp_path))
    with open(tmp_path / FOLDER / "history.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == list(COLUMNS)
    assert [r["party"] for r in rows] == ["PS", "CH", "AD"]
    assert rows[0]["seats"] == "91" and rows[0]["votes"] == "40.1"
    assert (
        as_csv(json.load(open(tmp_path / FOLDER / "history.json"))["estimates"]).count(
            "\n"
        )
        == 4
    )


def test_an_estimate_says_which_firms_its_leans_were_measured_against():
    before, after = _nowcast("2026-12-22"), _nowcast("2027-01-08", rule="measured")
    assert (
        entry(before, _draws())["house_reference"] == "all"
    )  # written before the choice existed
    assert entry(after, _draws())["house_reference"] == "measured"
