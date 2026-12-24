# Which firms a party's leans are measured against (24 Dec 2026)

The model gives each polling firm a lean for each party and holds a party's leans to add up to zero
over the firms: with no other sign of who is right, the firms are right on average. Until this change
it counted every firm since 2009. Marktest, Euroexpansão and Multidados stopped before Chega existed,
so their "lean for Chega" is a number no poll ever touched, and yet it took part in the sum.

That matters since May 2025. Every firm that polled the campaign had Chega well under its result, and the
random walk passes through the result, so all of them get a lean against Chega. The sum to zero then
gives the three silent firms the opposite lean, and the others keep part of theirs: the estimate added
about 0.7 points to what the polls say of Chega. It worked as a directional correction, the kind of
term the test of 24 November (`bias_test_2026-11-24.md`) looked at and did not adopt.

`--house-reference` in `src.forecast_rw` (`RWConfig.house_reference`) says which firms count:

- `measured`: for each party, only the firms that ever reported it. **What the live estimate runs**, by
  the owner's choice of 24 December 2026 (`forecast_rw.HOUSE_REFERENCE`);
- `all`: every firm. The form every backtest ran, and `RWConfig`'s own default, so that they can be
  repeated.

A run keeps its choice in `run.json` (`cfg.house_reference`; a run without it is an `all`). The export
passes it to the site (`nowcast.json`, `run.house_reference`), the figures beside the estimate follow the
run they belong to, and `history.json` marks each estimate, so the page of published estimates can say
from which date the rule changed. The rule enters with the first fit after the merge, at the next poll.

## The past does not separate them

The quick model (`src/models/poll_rw_fast.py`, the variances of the run of 22 December 2026) on six
elections at three distances. Mean absolute error in points over the parties that stood:

| days before the vote | all | measured |
|---|---|---|
| 56 | 1.82 | 1.82 |
| 28 | 1.71 | 1.72 |
| 7 | 1.20 | 1.20 |
| all 18 fits | 1.576 | 1.578 |

Chega's average miss is 1.91 points under the result with `all` and 1.93 with `measured`. No past fit
moves by more than 0.13 points for Chega, because the lean only appears after a large miss in one
direction, and 2025 was the first for a party younger than part of the archive.

## Today it is worth 0.7 points

The estimate of 22 December 2026, quick model:

| | PS | Chega | AD |
|---|---|---|---|
| share, `all` | 29.3 | 28.4 | 25.4 |
| share, `measured` | 29.6 | 27.7 | 25.6 |
| first in seats, `all` | 46% | 39% | 13% |
| first in seats, `measured` | 49% | 34% | 14% |

The full model says the same. Fitted with half the job's draws (4 x 1000+1000), against the run on the
site that day:

| | PS | Chega | AD |
|---|---|---|---|
| share, `all` (on the site) | 29.4 | 28.4 | 25.4 |
| share, `measured` | 29.8 | 27.6 | 25.7 |
| first in seats, `all` | 46% | 40% | 13% |
| first in seats, `measured` | 51% | 34% | 13% |

No divergences and every effective sample size above 840. One of its 11,882 values has an r-hat of
1.0102, just over the gate's 1.01. The largest r-hat falls as the draws grow: it was 1.0046 in the run on
the site, which has twice as many.

## Reading

The errors are the same, so this was a question of what the estimate should mean. `measured` says what
the rule claims to say: the firms that ask about a party are right about it on average. Whether polls
will miss Chega again belongs in the margins, and in the block that redoes the seats with 2025's miss.
