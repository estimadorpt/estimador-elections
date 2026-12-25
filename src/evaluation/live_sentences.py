"""Two sentences the live estimate prints by rule, tried on the past.

"Chega rose by almost 4 points in the polls over the last six months": the site names a change when it is a
point or more and larger than the 90% margin of the two weeks it compares (estimador-web `clearMoves`,
`src/lib/nowcast-moves.ts`). `moves` lets the same rule speak every four weeks since 2010, with the polls
known by then, and sets what it says beside the same weeks once every later poll and result is in. The rule
has only the bands the site publishes, one week at a time; `against_the_run` counts how often the run's own
draws, which hold both weeks at once, would have said something else.

"PS leads but is still about 16 points short of a majority": the party's share goes up, the others give way
in proportion, and the seats follow the swing from the last election's map (`majorityGap`, in the same file).
`winners` gives each election's winner the votes it really had on the map of every other election, and sets
the seats beside the ones it won.

    python -m src.evaluation.live_sentences RUN

RUN is the folder of an accepted nowcast, which lends the quick model its variances. The result is in
`docs/live_sentences_2026-12-25.md`.
"""

from __future__ import annotations

import argparse
import json
import os
from itertools import permutations
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from src.evaluation.backtest import PARTIES, load_truth, seats_for
from src.models.poll_rw_fast import likely_path, possible_shares
from src.models.poll_rw_model import RWConfig, prepare_rw_data
from src.nowcast_context import Estimates
from src.processing.district_swing import blend_swing, seats_from_district_shares

LOOK_BACK = (13, 26)  # weeks: the site's three and six months
SMALLEST = 1.0  # points
EVERY = 4  # weeks from one date to the next
SETTLED = 13  # weeks of later polls a date needs, for its past to have been read again
FRESH = pd.Timedelta(days=14)  # the site speaks when there is a new poll

Band = Tuple[np.ndarray, np.ndarray, np.ndarray]  # mean, low and high, by party


def clear(now: Band, then: Band) -> np.ndarray:
    """The changes the site names, in the bands' own unit (points); nan where it names none."""
    change = now[0] - then[0]
    margin = np.where(
        change > 0,
        np.hypot(now[0] - now[1], then[2] - then[0]),
        np.hypot(now[2] - now[0], then[0] - then[1]),
    )
    named = (np.abs(change) > margin) & (np.abs(change) >= SMALLEST)
    return np.where(named, change, np.nan)


def band(draws: np.ndarray) -> Band:
    """The mean and the 90% margin of draws (first axis), as the site publishes them."""
    low, high = np.quantile(draws, [0.05, 0.95], axis=0)
    return draws.mean(0), low, high


def moves(
    run_dir: str, reference: str = "measured", size: int = 2000, seed: int = 1
) -> pd.DataFrame:
    """One row for each date, look-back and party: the change `said` with the polls known by then (nan when the
    rule names none) and the change over the same weeks read `later`, with every poll and result.
    """
    with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as f:
        known = Estimates(run_dir, json.load(f))
    variances, rng = known.variances, np.random.default_rng(seed)
    whole = known.prepared()
    path = 100 * likely_path(whole, variances, reference)
    polled = pd.to_datetime(known.polls["date"])
    votes = sorted(pd.Timestamp(d) for d in known.data.historical_election_dates)
    rows = []
    for week in range(len(whole.grid) - 1 - SETTLED, 0, -EVERY):
        day = whole.grid[week]
        before = [d for d in votes if d < day]
        if not before or not ((polled <= day) & (polled > day - FRESH)).any():
            continue
        # The site's trend opens on the last election, so it looks back no further.
        back = [w for w in LOOK_BACK if day - pd.Timedelta(weeks=w) >= before[-1]]
        if not back:
            continue
        then = prepare_rw_data(
            known.polls,
            known.data.results_national,
            day,
            known.data.historical_election_dates,
            PARTIES,
            RWConfig(bias_sd_prior=1e-3),
        )
        last = len(then.grid) - 1
        weeks = [last] + [last - w for w in back]
        shares = 100 * possible_shares(then, variances, weeks, size, rng, reference)
        for k, w in enumerate(back, 1):
            said = clear(band(shares[:, 0]), band(shares[:, k]))
            later = path[week] - path[week - w]
            for j, party in enumerate(PARTIES):
                if then.exists[last - w, j]:
                    rows.append((day, w, party, said[j], later[j]))
    return pd.DataFrame(rows, columns=["date", "weeks", "party", "said", "later"])


def against_the_run(run_dir: str) -> pd.DataFrame:
    """The changes of the run's own path since the last election: whether the rule names each one, and whether
    the run's draws of both weeks together do."""
    start = str(max(load_truth()[1]).date())  # the trace writes its weeks as text
    with xr.open_zarr(os.path.join(run_dir, "trace.zarr"), group="posterior") as post:
        opinion = post["eta"].sel(parties=PARTIES, time=slice(start, None))
        level = opinion.stack(draws=("chain", "draw"))
        level = level.transpose("draws", "time", "parties").values
        days = pd.DatetimeIndex(opinion.time.values.astype(str))
    weight = np.exp(level - level.max(-1, keepdims=True))
    shares = 100 * weight / weight.sum(-1, keepdims=True)
    rows = []
    for w in LOOK_BACK:
        # A year back the run keeps one week in four, so not every week has another one w weeks before.
        for now, then in enumerate(days.get_indexer(days - pd.Timedelta(weeks=w))):
            if then < 0:
                continue
            rule = clear(band(shares[:, now]), band(shares[:, then]))
            change, low, high = band(shares[:, now] - shares[:, then])
            draws = ((low > 0) | (high < 0)) & (np.abs(change) >= SMALLEST)
            rows += [
                (days[now], w, *row) for row in zip(PARTIES, ~np.isnan(rule), draws)
            ]
    return pd.DataFrame(rows, columns=["date", "weeks", "party", "rule", "draws"])


def winners() -> pd.DataFrame:
    """Each election's winner on the map of every other one, with the national votes it really had: the seats
    the swing gives it in the 20 districts and the ones it won there."""
    district, national, sizes = load_truth()
    rows = []
    for on, of in permutations(sorted(national), 2):
        seats = seats_for(of, sizes.index)
        shares = blend_swing(
            national[of].values[None], national[on].values, district[on].values
        )
        first = int(np.argmax(national[of].values))
        said, won = (
            int(seats_from_district_shares(x, seats)[0].sum(0)[first])
            for x in (shares, district[of].values[None])
        )
        gain = 100 * (national[of].iloc[first] - national[on].iloc[first])
        rows.append((on.year, of.year, PARTIES[first], gain, said, won))
    return pd.DataFrame(
        rows, columns=["map", "election", "party", "gain", "said", "won"]
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="an accepted nowcast's folder")
    args = ap.parse_args(argv)

    for reference in ("measured", "all"):
        tried = moves(args.run, reference)
        named = tried.dropna(subset="said")
        turned = np.sign(named.later) != np.sign(named.said)
        halved = ~turned & (named.later.abs() < named.said.abs() / 2)
        print(
            f"\nWhat moved, leans against {reference} firms: {tried.date.nunique()} dates, "
            f"{tried.date.min():%d %b %Y} to {tried.date.max():%d %b %Y}\n"
            f"  {len(named)} changes named on {named.date.nunique()} dates; read again later, "
            f"{turned.sum()} turned round and {halved.sum()} were less than half\n"
            f"  size said {named.said.abs().mean():.2f} points, later "
            f"{(named.later * np.sign(named.said)).mean():.2f}"
        )
        print(
            named.groupby(["weeks", "party"]).size().unstack(fill_value=0).to_string()
        )

    both = against_the_run(args.run)
    print(
        f"\nThe rule beside the run's own draws, {len(both)} changes since the last election: "
        f"{(both.rule & both.draws).sum()} named by both, {(both.rule & ~both.draws).sum()} only by the rule, "
        f"{(~both.rule & both.draws).sum()} only by the draws"
    )

    table = winners()
    off = (table.said - table.won).abs()
    print(
        f"\nWinners on other maps: {len(table)} cases, off by {off.mean():.1f} seats on average, "
        f"{off.max()} at worst"
    )
    far = table.gain >= 10
    print(
        f"  where the winner gains 10 points or more ({far.sum()}): {off[far].mean():.1f} and {off[far].max()}"
    )
    print(
        table.assign(off=table.said - table.won)
        .pivot(index="map", columns="election", values="off")
        .to_string()
    )


if __name__ == "__main__":
    main()
