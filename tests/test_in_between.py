import numpy as np
import pandas as pd
import pytest

from src.election_night.expected import MEMORY_YEARS
from src.evaluation.backtest import load_truth
from src.processing.district_swing import (
    add_surprise,
    blend_swing,
    calibrate_sqrt_noise,
    district_posterior_from_national,
)
from src.processing.in_between import carried, carried_before, held, surprise

NATIONAL = pd.Series({"AD": 0.5, "PS": 0.4, "CH": 0.1})
DISTRICT = pd.DataFrame(
    [[0.6, 0.3, 0.1], [0.4, 0.5, 0.1]], index=["North", "South"], columns=NATIONAL.index
)


def votes(rows, columns):
    return pd.DataFrame(rows, index=["North", "South"], columns=columns, dtype=float)


def test_no_surprise_where_the_country_moved_evenly():
    # everyone repeats the last result
    same = votes(
        [[600, 300, 100, 1000], [400, 500, 100, 1000]], ["AD", "PS", "CH", "votes"]
    )
    assert np.allclose(surprise(same, NATIONAL, DISTRICT), 0)


def test_the_surprise_falls_where_the_party_did_better():
    # Chega doubles its vote, all of it in the south; the others did not stand
    south = votes([[100, 1000], [300, 1000]], ["CH", "votes"])
    gap = surprise(south, NATIONAL, DISTRICT)
    assert gap.loc["South", "CH"] > 0 > gap.loc["North", "CH"]
    assert np.isclose(gap.CH.sum(), 0)  # as many voters in each
    assert (gap[["AD", "PS"]] == 0).all().all()


def test_shares_move_with_the_surprise_and_a_party_without_a_list_stays_out():
    shares = np.array([[[0.6, 0.4, 0.0], [0.4, 0.5, 0.1]]])
    assert np.allclose(add_surprise(shares, np.zeros((2, 3))), shares)
    out = add_surprise(shares, np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.1]]))
    assert np.allclose(out.sum(-1), 1)
    assert out[0, 0, 2] == 0
    assert out[0, 1, 2] > 0.1


def test_the_elections_between_two_dates():
    d = pd.Timestamp
    assert held(d("2022-01-30"), d("2024-03-10")) == []
    assert held(d("2024-03-10"), d("2025-05-18")) == ["europeias_2024"]
    assert held(d("2025-05-18"), d("2026-01-01")) == []  # not held yet on that day
    assert held(d("2019-10-06"), d("2025-05-18")) == [
        "presidenciais_2021",
        "europeias_2024",
    ]


def test_the_older_the_last_result_the_more_is_carried():
    district, national, _ = load_truth()
    last = pd.Timestamp("2025-05-18")
    one = carried(["presidenciais_2026"], last, national[last], district[last])
    earlier = carried(
        ["presidenciais_2026"],
        last - pd.Timedelta(days=730),
        national[last],
        district[last],
    )
    assert set(one.columns[(one != 0).any()]) == {
        "CH"
    }  # only its leader's own vote counts
    years = (pd.Timestamp("2026-01-18") - last).days / 365.25
    ratio = ((years + 730 / 365.25) / (years + 730 / 365.25 + MEMORY_YEARS)) / (
        years / (years + MEMORY_YEARS)
    )
    assert np.allclose(earlier.CH, one.CH * ratio)


@pytest.mark.parametrize("year, gain", [("2015", 0.2), ("2019", 0.2), ("2022", 0.05)])
def test_it_would_have_placed_past_votes_better(year, gain):
    """Given the true national vote, the error of the shares by district falls."""
    district, national, _ = load_truth()
    dates = sorted(national)
    target = next(d for d in dates if str(d).startswith(year))
    last = dates[dates.index(target) - 1]
    plain = blend_swing(
        national[target].to_numpy()[None],
        national[last].to_numpy(),
        district[last].to_numpy(),
    )
    moved = add_surprise(plain, carried_before(national, district)[target])
    error = lambda x: np.abs(x[0] - district[target].to_numpy()).mean()
    assert error(moved) < (1 - gain) * error(plain)


def test_the_noise_is_measured_around_the_moved_shares():
    district, national, seats = load_truth()
    target = pd.Timestamp("2029-10-07")
    plain = calibrate_sqrt_noise(district, national, target, seats.values)
    moved = calibrate_sqrt_noise(
        district,
        national,
        target,
        seats.values,
        surprises=carried_before(national, district),
    )
    assert 0.02 <= moved <= plain


def test_the_forecast_carries_it_only_when_asked():
    xr = pytest.importorskip("xarray")
    district, national, _ = load_truth()
    last = max(national)
    parties = [
        "AD",
        "PS",
        "CH",
        "IL",
        "L",
        "CDU",
        "BE",
        "PAN",
    ]  # a different order on purpose
    nat = xr.DataArray(
        national[last][parties].to_numpy()[None, None],
        dims=("chain", "draw", "parties_complete"),
        coords={"chain": [0], "draw": [0], "parties_complete": parties},
    )
    draw = lambda **k: district_posterior_from_national(
        nat, "2029-10-07", noise=False, **k
    )[0, 0]
    assert np.allclose(draw(), district[last][parties])
    moved = draw(in_between=["presidenciais_2026"])
    change = (moved - draw()).sel(parties_complete="CH")
    ventura = carried(["presidenciais_2026"], last, national[last], district[last]).CH
    assert (np.sign(change.values) == np.sign(ventura.to_numpy())).all()
