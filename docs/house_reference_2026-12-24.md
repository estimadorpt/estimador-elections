# Which firms a party's leans are measured against (24 Dec 2026)

The model gives each polling firm a lean for each party and holds a party's leans to add up to zero
over the firms: with no other sign of who is right, the firms are right on average. It counts every
firm since 2009. Marktest, Euroexpansão and Multidados stopped before Chega existed, so their "lean for
Chega" is a number no poll ever touched, and yet it takes part in the sum.

That matters since May 2025. Every firm that polled the campaign had Chega well under its result, and the
random walk passes through the result, so all of them get a lean against Chega. The sum to zero then
gives the three silent firms the opposite lean, and the others keep part of theirs: the estimate adds
about 0.7 points to what the polls say of Chega. It works as a directional correction, the kind of
term the test of 24 November (`bias_test_2026-11-24.md`) looked at and did not adopt.

`RWConfig.house_reference` (`--house-reference` in `src.forecast_rw`) says which firms count:

- `all`: every firm, as today. The default, and what the live job runs;
- `measured`: for each party, only the firms that ever reported it.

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

## Reading

The errors are the same, so this is a question of what the estimate should mean. `measured` says what
the rule claims to say: the firms that ask about a party are right about it on average. Whether polls
will miss Chega again belongs in the margins, and in the block that redoes the seats with 2025's miss.
Changing it moves the published figures, so it waits for the owner; `context.json` carries both
(`firms.all`, `firms.measured`).
