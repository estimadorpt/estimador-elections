"""Rows of data/marktest_polls.csv corrected against the polls' own ERC deposits."""

import pandas as pd

from src.data.dataset import ElectionDataset


def test_aximage_november_2015_is_not_dropped_as_an_exit_poll():
    # Marktest's list dated it 30 September to 4 October 2015, the election day, so
    # drop_election_day_polls took it for an exit poll. The deposit (2015076, p2) says
    # 31 October to 4 November 2015.
    dataset = ElectionDataset(
        election_date="2029-10-07", baseline_timescales=[365], election_timescales=[60]
    )
    polls = dataset.polls
    dates = pd.to_datetime(polls["date"])

    november = polls[(polls["pollster"] == "Aximage") & (dates == "2015-11-04")]
    assert len(november) == 1
    # It belongs to the cycle that ended in 2019, not to the election it was mistaken for.
    assert pd.Timestamp(november["election_date"].iloc[0]) == pd.Timestamp("2019-10-06")
    # The exit polls are still dropped: no poll is left on an election day.
    assert not dates.isin(pd.to_datetime(dataset.historical_election_dates)).any()
