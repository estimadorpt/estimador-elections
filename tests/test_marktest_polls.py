"""Rows of data/marktest_polls.csv corrected against the polls' own ERC deposits."""

import pandas as pd
import pytest

from src.data.dataset import ElectionDataset
from src.data.loaders import load_marktest_polls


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


@pytest.fixture(scope="module")
def marktest():
    return load_marktest_polls()


# One set of interviews asked the vote twice, each time with another party leader, and the
# list held both answers as polls. The first scenario asked is kept, the rule of the ERC files.
@pytest.mark.parametrize(
    "pollster, date, n, ps, ad",
    [
        # 2021178: the questionnaire (p3) prints Rio in both scenarios, so the report's order
        # decides (p26 and p27): Rio, then Rangel.
        ("Pitagórica", "2021-11-15", 625, 38.2, 32.1 + 0.8),
        # 2022035: Q9 asks with Rio, Q10 with Montenegro (questionnaire p2, report p86).
        ("Pitagórica", "2022-02-20", 600, 37.1, 31.7 + 1.4),
        # 2022043: Q11 scenario 1 is Moreira da Silva, 2 is Montenegro (questionnaire p2, report p93).
        ("Pitagórica", "2022-04-24", 625, 42.3, 19.9 + 1.7),
        # 2023056: SV2 asks with Carneiro, SV3 with Pedro Nuno Santos (QR part 1 p36 and p37, report p23).
        ("ICS/ISCTE/GFK Metris", "2023-11-27", 803, 30.0, 25.0 + 2.0),
    ],
)
def test_two_leader_scenarios_are_one_poll(marktest, pollster, date, n, ps, ad):
    rows = marktest[(marktest["pollster"] == pollster) & (pd.to_datetime(marktest["date"]) == date)]
    assert len(rows) == 1
    assert int(rows["sample_size"].iloc[0]) == n
    assert rows["PS"].iloc[0] == pytest.approx(ps / 100, abs=1e-6)
    assert rows["AD"].iloc[0] == pytest.approx(ad / 100, abs=1e-6)


@pytest.mark.parametrize(
    "pollster, date, n",
    [
        ("ICS/ISCTE/GFK Metris", "2020-09-24", 801),  # 2020055, Ficha Técnica p2 and p3
        ("Pitagórica", "2022-10-17", 828),  # 2022061, Ficha Técnica p2 and p4
        ("Intercampus", "2023-03-15", 613),  # 2023013, Ficha Técnica p2 and p3
        # The list had no size here, and the loader put the list's average (1,327) in its place.
        ("Intercampus", "2023-04-12", 610),  # 2023018, Ficha Técnica p2 and p3
        ("ICS/ISCTE/GFK Metris", "2023-05-28", 1204),  # 2023024, Ficha Técnica p2 and p3
    ],
)
def test_sample_size_is_the_deposits(marktest, pollster, date, n):
    rows = marktest[(marktest["pollster"] == pollster) & (pd.to_datetime(marktest["date"]) == date)]
    assert [int(v) for v in rows["sample_size"]] == [n]


def test_no_set_of_interviews_is_counted_twice():
    raw = pd.read_csv("data/marktest_polls.csv")
    key = ["Pollster", "Fieldwork Start", "Fieldwork End", "Sample Size"]
    assert not raw.duplicated(key).any(), raw[raw.duplicated(key, keep=False)][key]
