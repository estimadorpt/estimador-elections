"""The blocks beside the live estimate: the quick model, and what is worked out from it."""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import src.export_nowcast_web as export
from src.evaluation.backtest import PARTIES, load_truth
from src.forecast_rw import PLACEHOLDER_ELECTION
from src.models.poll_rw_fast import Variances, national_shares
from src.models.poll_rw_model import RWConfig, prepare_rw_data
from src.nowcast_context import (
    ContextError,
    Seats,
    distance,
    first_place,
    governments,
    joint_lists,
    outside,
    past_misses,
    poll_log,
    shifted,
)
from src.processing.district_swing import (
    district_posterior_from_national,
    seats_from_district_shares,
)

RESULT = "2025-05-18"
IN_BETWEEN = ["presidenciais_2026"]  # carried by the districts of the run below
SOME = ["PS", "CH", "AD"]
KNOWN = Variances(step=np.full(3, 0.03), house=np.full(3, 0.1), concentration=500.0)


# --- the quick model ---


def _polls(rows):
    return pd.DataFrame(
        [
            {"date": d, "pollster": f, **dict(zip(SOME, counts))}
            for d, f, *counts in rows
        ]
    )


def _data(rows, target="2026-06-01"):
    result = pd.DataFrame(
        [{"election_date": RESULT, "PS": 300_000, "CH": 300_000, "AD": 400_000}]
    )
    return prepare_rw_data(_polls(rows), result, target, [RESULT], SOME, RWConfig())


def test_quick_model_moves_from_the_result_towards_the_polls():
    rows = [
        (f"2026-05-{d:02d}", firm, 400, 300, 300)
        for d in (4, 11, 18, 25)
        for firm in ("A", "B", "C")
    ]
    one, all_twelve = (national_shares(_data(r), KNOWN) for r in (rows[:1], rows))
    assert one.sum() == pytest.approx(1) and all_twelve.sum() == pytest.approx(1)
    assert (
        0.30 < one[0] < all_twelve[0] < 0.401
    )  # PS: 30% at the election, 40% in every poll
    assert 0.299 < all_twelve[2] < one[2] < 0.40


def test_quick_model_leaves_out_a_party_that_does_not_exist_yet():
    polls = _data([("2026-05-04", "A", 400, 0, 600)])
    polls.exists[:, 1] = False
    polls.result_counts[:, 1] = 0
    assert national_shares(polls, KNOWN)[1] == 0


def test_leans_can_be_measured_only_against_the_firms_that_asked():
    # Firm "Old" polled before Chega and never asked about it; "New" always gives it more than the result did.
    rows = [("2025-06-10", "Old", 450, 0, 550)] + [
        (f"2026-05-{d:02d}", "New", 300, 400, 300) for d in (4, 11, 18, 25)
    ]
    data = _data(rows)
    everyone, measured = (
        national_shares(data, KNOWN, r)[1] for r in ("all", "measured")
    )
    assert (
        everyone < measured
    )  # with Old counted, part of New's figure is put down to its lean
    with pytest.raises(ValueError):
        national_shares(data, KNOWN, "some")


# --- seats ---


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A small run whose seat draws come from the functions the live run uses."""
    folder = tmp_path_factory.mktemp("run")
    _, national, _ = load_truth()
    last = national[pd.Timestamp(RESULT)][PARTIES].to_numpy()
    rng = np.random.default_rng(1)
    draws = last * np.exp(0.12 * rng.normal(size=(40, len(PARTIES))))
    draws /= draws.sum(1, keepdims=True)
    np.save(folder / "national_draws.npy", draws)
    shares = district_posterior_from_national(
        xr.DataArray(
            draws[None],
            dims=("chain", "draw", "parties_complete"),
            coords={"chain": [0], "draw": np.arange(40), "parties_complete": PARTIES},
        ),
        PLACEHOLDER_ELECTION,
        in_between=IN_BETWEEN,
    )
    from src.data.loaders import load_district_config

    config = load_district_config()
    home = seats_from_district_shares(
        shares.values[0], [config[d] for d in shares["districts"].values]
    ).sum(1)
    abroad = {
        "S_2025": {"CH": 2, "AD": 2},
        "S_2024": {"CH": 2, "PS": 1, "AD": 1},
        "S_2022": {"PS": 3, "AD": 1},
    }
    rows = [
        {
            **{p: int(h[i]) + extra.get(p, 0) for i, p in enumerate(PARTIES)},
            "original_sample_id": k,
            "diaspora_scenario_applied": name,
        }
        for k, h in enumerate(home)
        for name, extra in abroad.items()
    ]
    (folder / "seat_forecast_simulations.json").write_text(json.dumps(rows))
    (folder / "run.json").write_text(json.dumps({"in_between": IN_BETWEEN}))
    return folder


def test_seats_are_the_runs_own_and_all_230(run_dir):
    seats = Seats(str(run_dir))
    published = pd.DataFrame(
        json.loads((run_dir / "seat_forecast_simulations.json").read_text())
    )
    shown = published[published["diaspora_scenario_applied"].isin(["S_2024", "S_2025"])]
    drawn = seats.draw(seats.national)
    assert (drawn.sum(axis=1) == 230).all()
    assert drawn.mean().to_dict() == pytest.approx(shown[PARTIES].mean().to_dict())


def test_the_chances_of_each_seat_add_up_to_the_estimate(run_dir):
    seats = Seats(str(run_dir))
    circles = seats.chances()
    assert len(circles) == 20 and sum(c["seats"] for c in circles.values()) == 226
    total = dict.fromkeys(PARTIES, 0.0)
    for circle in circles.values():
        for party, reached in circle["at_least"].items():
            assert reached == sorted(reached, reverse=True) and 0 < reached[0] <= 1
            total[party] += sum(reached)
        # one of the parties takes every seat, so the chances add up to the seats
        assert sum(map(sum, circle["at_least"].values())) == pytest.approx(
            circle["seats"], abs=0.01
        )
    home = seats.draw(seats.national).mean() - np.mean(seats.abroad, axis=0)
    assert [total[p] for p in PARTIES] == pytest.approx(list(home), abs=0.01)


def test_seats_refuse_a_run_they_cannot_reproduce(run_dir, tmp_path):
    (tmp_path / "national_draws.npy").write_bytes(
        (run_dir / "national_draws.npy").read_bytes()
    )
    rows = json.loads((run_dir / "seat_forecast_simulations.json").read_text())
    for row in rows[::7]:
        row["PS"], row["CH"] = row["PS"] + 1, row["CH"] - 1
    (tmp_path / "seat_forecast_simulations.json").write_text(json.dumps(rows))
    (tmp_path / "run.json").write_text((run_dir / "run.json").read_text())
    with pytest.raises(ContextError):
        Seats(str(tmp_path))


def test_seats_follow_the_rule_the_run_was_made_with(run_dir, tmp_path):
    # a run from before the districts carried the elections held in between says nothing of them
    for name in ("national_draws.npy", "seat_forecast_simulations.json"):
        (tmp_path / name).write_bytes((run_dir / name).read_bytes())
    (tmp_path / "run.json").write_text("{}")
    with pytest.raises(ContextError):
        Seats(str(tmp_path))


def test_one_list_never_gets_fewer_seats_than_its_parties_apart(run_dir):
    for row in joint_lists(Seats(str(run_dir))):
        assert row["together"] >= row["apart"]
        assert sum(row["seats"].values()) == pytest.approx(230, abs=0.05)


def test_the_seat_of_a_party_the_polls_leave_out(run_dir):
    (jpp,) = outside(Seats(run_dir))
    assert (jpp["party"], jpp["circle"], jpp["year"]) == ("JPP", "Madeira", 2025)
    assert (jpp["of"], jpp["had"]) == (6, 1)
    assert jpp["share"] == 12.9  # 17,115 of the nine lists' 132,788
    whole, part, half = jpp["keeps"]
    assert whole["wins"] >= part["wins"] >= half["wins"]
    for kept in jpp["keeps"]:  # a seat won is a seat somebody else no longer has
        assert sum(kept["from"].values()) == pytest.approx(kept["wins"], abs=0.02)


def test_shifted_shares_stay_shares():
    moved = shifted(np.array([[0.5, 0.49, 0.01]]), np.array([0.03, 0.0, -0.03]))
    assert moved.sum() == pytest.approx(1) and (moved > 0).all() and moved[0, 0] > 0.5


def test_first_place_sets_ties_apart():
    draws = pd.DataFrame(
        {"PS": [80, 70, 75, 60], "CH": [70, 80, 75, 90], "AD": [76, 76, 76, 76]}
    )
    assert first_place(draws) == {"CH": 0.5, "PS": 0.25, "AD": 0.25, "tie": 0.0}
    assert first_place(pd.DataFrame({"PS": [75, 80], "CH": [75, 70]})) == {
        "PS": 0.5,
        "tie": 0.5,
    }


def test_past_misses_are_the_results_minus_the_polls():
    found = past_misses()
    assert set(found) == {"2022", "2024", "2025"}
    for miss in found.values():
        assert miss.sum() == pytest.approx(0, abs=1e-9)
    by = {y: dict(zip(PARTIES, m)) for y, m in found.items()}
    assert (
        by["2022"]["PS"] > 0.04 and by["2022"]["AD"] < -0.02
    )  # the majority no poll had seen
    assert by["2025"]["CH"] > 0.02 and by["2025"]["PS"] < -0.02


# --- polls and governments ---


class _Average:
    """Stands in for the quick model: the plain average of the polls it is given."""

    printed = {"Pitagorica": "Pitagórica"}

    def __init__(self, polls):
        self.polls = polls

    def __call__(self, keep):
        x = self.polls.loc[keep, PARTIES].to_numpy(float)
        return (x / x.sum(1, keepdims=True)).mean(0)


def test_poll_log_adds_up_to_the_whole_move():
    rng = np.random.default_rng(3)
    polls = pd.DataFrame(rng.integers(50, 400, (9, len(PARTIES))), columns=PARTIES)
    polls["date"], polls["pollster"] = (
        pd.date_range("2026-10-01", periods=9, freq="W"),
        ["Pitagorica", "B", "C"] * 3,
    )
    estimates = _Average(polls)
    log = poll_log(estimates, shown=4)
    assert [r["date"] for r in log] == sorted((r["date"] for r in log), reverse=True)
    assert log[2]["pollster"] == "Pitagórica"
    move = 100 * (estimates(np.full(9, True)) - estimates(np.arange(9) < 5))
    for i, p in enumerate(PARTIES):
        assert sum(r["change"][p] for r in log) == pytest.approx(move[i], abs=0.03)


def test_a_firm_counts_once_a_quarter_in_a_governments_line():
    base = {p: 0 for p in PARTIES}
    rows = [
        {**base, "date": f"2025-06-{d:02d}", "pollster": "Busy", "AD": 200, "PS": 800}
        for d in (2, 9, 16, 23)
    ]
    rows += [{**base, "date": "2025-06-30", "pollster": "Quiet", "AD": 400, "PS": 600}]
    now = governments(pd.DataFrame(rows), "2025-07-15")[-1]
    assert now["name"] == "Montenegro II" and now["next"] is None
    (quarter,) = now["quarters"]
    assert quarter["polls"] == 5 and quarter["firms"] == 2
    assert quarter["gap"] == pytest.approx(
        30 - now["result"], abs=0.06
    )  # not the 24 of the five polls


def test_who_won_next_time_is_told_by_the_votes():
    base = {p: 100 for p in PARTIES}
    polls = pd.DataFrame([{**base, "date": "2025-06-02", "pollster": "A"}])
    came_first = {g["name"]: g["next_first"] for g in governments(polls, "2025-07-15")}
    assert came_first["Passos Coelho"] is True  # lost votes, and still first in 2015
    assert came_first["Costa III"] is False
    assert came_first["Montenegro II"] is None


def test_distance_sees_only_the_polls_of_its_own_days():
    _, national, _ = load_truth()
    result = (
        100
        * national[pd.Timestamp(RESULT)][PARTIES]
        / national[pd.Timestamp(RESULT)][PARTIES].sum()
    )

    def poll(date, ad):  # right about everyone, but for `ad` points taken from the PS
        shares = result.copy()
        shares["AD"], shares["PS"] = shares["AD"] + ad, shares["PS"] - ad
        return {**(100 * shares).to_dict(), "date": date, "pollster": "A"}

    rows = [poll("2025-05-08", 1), poll("2025-05-12", 2)]  # the last two weeks
    rows += [poll("2024-12-01", 9), poll("2024-12-05", 9)]  # about six months before
    rows += [
        poll("2024-01-05", 50)
    ]  # before the election of March 2024: not this one's
    near, far = distance(pd.DataFrame(rows))
    assert near["days"] == [0, 14] and near["elections"] == 1 and near["cases"] == 3
    assert near["error"] == pytest.approx(1.0, abs=0.06)  # 1.5, 1.5 and none for Chega
    assert far["days"] == [120, 240] and far["error"] == pytest.approx(6.0, abs=0.06)


def test_the_estimate_never_waits_for_these_blocks(monkeypatch, capsys):
    import src.nowcast_context as module

    def broken(*_):
        raise ContextError("not the same polls")

    monkeypatch.setattr(module, "build", broken)
    made = export.beside("context.json", lambda: export.context("anywhere", RESULT))
    assert made is None
    assert "not the same polls" in capsys.readouterr().err
