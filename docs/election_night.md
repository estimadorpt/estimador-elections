# Election night projection

`src/election_night/` turns a partial count into votes and seats with margins. It was written in
December 2026 and replayed on the nights of 2015, 2019, 2022, 2024 and 2025. The website shows the
2025 replay at `/eleicoes/noite-eleitoral`.

## The problem

Results come out parish by parish and each parish's result is final. Small parishes finish first: with
1% of the votes counted in 2025 about 300 parishes were in, 287 of them with under 1,000 voters and none
with over 20,000. They give AD ten points more than the country does, so for hours the count is a poor
guide to the result.

## How it works

1. **What each parish is expected to give** (`expected.py`). The last legislative result, moved to the
   polls' national shares: a falling party loses in proportion everywhere, a rising one gains half in
   proportion and half evenly. A European election held in between adds a slope that is learned on the
   night; so does a presidential one, for Chega alone, whose leader was the candidate (André Ventura's
   map of 2021 was already the party's map of 2022, while the candidates backed by Iniciativa Liberal,
   CDU and Bloco said nothing about theirs).
2. **The surprise.** For each counted parish, the square root of the share counted minus the square root
   of the share expected, for eight parties, other lists, and blank and spoilt votes; for turnout, the
   same on the logit scale. On the square-root scale the luck of who lives in a small parish is the same
   size for every party.
3. **How a surprise travels** (`covariance.py`). A Gaussian process over the parishes whose covariance is
   a sum of fifteen links: size, past turnout, past vote, schooling, twelve census components and their
   squares, earlier surprises, district, municipality, distance (25 and 100 km) and kind of parish. Their
   variances are learned by maximum likelihood on earlier elections only (`learn.py`, `links.json`),
   pooled across parties. A surprise shared by the whole country has a wide prior of its own.
4. **What is still out.** The process gives every uncounted parish a mean and a joint error. The polls
   (and an exit poll, if one is given) enter last, as measurements of the national total, so they fade by
   themselves as the count grows.
5. **Seats.** 4,000 draws of votes by constituency go through D'Hondt.

## What the replays show

`replay.py`. Links learned only from earlier elections, polls as they stood two days before. Mean over
five nights of the largest error on the big parties, in points (three simulated orders each):

| votes counted | count | uniform swing | regression | projection |
|---|---|---|---|---|
| none | | | | 3.3 |
| 0.5% | 8.5 | 2.1 | 2.6 | 1.5 |
| 1% | 7.6 | 2.0 | 2.5 | 1.2 |
| 2% | 7.2 | 2.0 | 1.6 | 0.9 |
| 5% | 5.5 | 1.8 | 1.1 | 0.6 |
| 10% | 5.3 | 1.8 | 0.6 | 0.4 |
| 20% | 4.5 | 1.7 | 0.4 | 0.3 |
| 50% | 2.6 | 1.0 | 0.1 | 0.1 |

`regression` is a ridge regression of the change on past vote, size, turnout, census traits and
constituency, close to what the Washington Post's elex-model does with its default settings.

- Seats in the wrong party, of 226: 10.5 before the count, 4.9 at 1%, 3.2 at 5%, 2.2 at 20%, 0.9 at 50%.
- The 90% margins held 84 to 91% of the time up to a third of the count, 90 to 99% after it.
- The real winner in seats had 98% or more from 0.5% counted in four of the nights. In 2024, when AD and
  PS finished two seats apart, one replay gave the runner-up 78% at 5% counted.
- Other orders of publication (one seed each, error at 1% and 5% counted):

| order | count | regression | projection |
|---|---|---|---|
| small first, less luck | 10.3, 7.0 | 3.1, 1.4 | 1.4, 0.8 |
| districts together | 5.3, 4.6 | 2.3, 0.7 | 1.7, 0.7 |
| municipalities together | 7.5, 5.7 | 2.2, 1.1 | 1.3, 0.8 |
| north first | 12.6, 10.1 | 2.9, 1.5 | 1.7, 1.0 |
| south first | 11.4, 2.8 | 6.1, 2.3 | 2.2, 1.3 |
| at random | 4.4, 2.3 | 1.0, 0.3 | 0.6, 0.1 |

## What to keep in mind

- **The order of publication is simulated.** Nobody kept the real one. `replay.order(…, "size")` (log of
  the roll plus noise of 0.9, the Azores an hour later) lands within half a point of the counts reported
  on the night of 2025 at 20:14 (1,227 parishes) and at 21:00. The next night should be recorded.
- **The margins' width was set on these same nights.** One factor, `SPREAD = 2.2`, multiplies every link
  variance. The next night may go worse than the table says.
- **Where it misses early.** The most educated city parishes report last and are the least like the first
  ones. Livre, and Iniciativa Liberal in 2022, start 0.2 to 1.2 points too low.
- **Tried and dropped: margins that adapt to the night.** Reading the size of the links from the parishes
  counted so far made the margins hold only 75% of the time: the villages that come first are calm, and
  say nothing about the cities.
- **Exit polls** are optional (`Night.draws(exit_poll=…)`) and the published replay does not use them. On
  these nights they cut the error before the count from 3.3 to 1.8 points and changed little after 2%.
- **Emigration** (4 seats) is counted days later and is not projected.
- **"Other lists"** compete for seats with the share their largest list had last time in that
  constituency, so JPP can win its seat in Madeira.
- **The parish map changed in 2025** (merged parishes split again, 3,259 in January 2026). The next night
  needs a match from the new parishes to the ones used here.

## Commands

```bash
python -m scripts.build_election_night_inputs          # parish traits, European and presidential votes
python -m src.election_night.learn                     # links.json, about 90 seconds
python -m src.election_night.replay --orders size --seeds 3 --jobs 3 --out outputs/night_replay.parquet
python -m src.election_night.export_web --web ../estimador-web --record outputs/night_replay.parquet
python -m src.election_night.export_web --draws outputs/night_2025.npz   # the national votes, draw by draw
```

Before any count the same model gives the vote in each municipality: see `docs/municipalities.md`.
