# Election night projection

`src/election_night/` turns a partial count into votes and seats with margins. It was written in
December 2026 and replayed on the nights of 2015, 2019, 2022, 2024 and 2025, that of 2019 at the times
the parishes really came in. The website shows the last four at `/eleicoes/noite-eleitoral`, with a needle
for who wins and by how much. The same page follows the next night as it happens: see
[On the night](#on-the-night).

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
5. **Seats.** 4,000 draws of votes by constituency go through D'Hondt. PSD and CDS are one party
   throughout (AD), but where they stood apart (2019, most of 2022) the seats are those of two lists. How
   AD's votes divide between the two starts from the last time CDS stood there and rests on it less and
   less as the constituency fills up, so a complete count gives the official seats.
6. **The needle.** For each pair of the three big parties, how far ahead the second is in votes and in
   seats: the mean, the 90% range and the chance of being ahead (`export_web.leads`). The page puts the
   needle between the two parties likeliest to win.

## What the replays show

`replay.py`. Links learned only from earlier elections, polls as they stood two days before. Mean over
five nights of the largest error on the big parties, in points (three simulated orders each):

| votes counted | count | uniform swing | regression | projection |
|---|---|---|---|---|
| none | | | | 3.4 |
| 0.5% | 8.5 | 2.1 | 2.6 | 1.5 |
| 1% | 7.6 | 2.0 | 2.5 | 1.2 |
| 2% | 7.2 | 2.0 | 1.6 | 0.9 |
| 5% | 5.5 | 1.8 | 1.1 | 0.6 |
| 10% | 5.3 | 1.8 | 0.6 | 0.4 |
| 20% | 4.5 | 1.7 | 0.4 | 0.3 |
| 50% | 2.6 | 1.0 | 0.1 | 0.1 |

`regression` is a ridge regression of the change on past vote, size, turnout, census traits and
constituency, close to what the Washington Post's elex-model does with its default settings.

- Seats in the wrong party, of 226: 11.1 before the count, 5.5 at 1%, 3.7 at 5%, 2.2 at 20%, 1.0 at 50%.
- The 90% margins held 84 to 92% of the time up to a third of the count, 90 to 99% after it.
- The real winner in seats had 98% or more from 0.5% counted in four of the nights. In 2024, when AD and
  PS finished two seats apart, one replay gave the runner-up 80% at 5% counted.
- Other orders of publication (one seed each, error at 1% and 5% counted):

| order | count | regression | projection |
|---|---|---|---|
| small first, less luck | 10.3, 7.0 | 3.1, 1.4 | 1.4, 0.8 |
| districts together | 5.3, 4.6 | 2.3, 0.7 | 1.7, 0.7 |
| municipalities together | 7.5, 5.7 | 2.2, 1.1 | 1.3, 0.8 |
| north first | 12.6, 10.1 | 2.9, 1.5 | 1.7, 1.0 |
| south first | 11.4, 2.8 | 6.1, 2.3 | 2.2, 1.3 |
| at random | 4.4, 2.3 | 1.0, 0.3 | 0.6, 0.1 |

## The night of 2019, by the clock

One count was recorded as it happened: Nuno Moniz saved the totals of every district every five minutes
on 6 October 2019 (*Real-time Election Results: Portugal 2019*, UCI Machine Learning Repository,
https://doi.org/10.24432/C5NS5M, CC BY 4.0). `scripts/rebuild_count_2019.py` finds which parishes came in
at each step, as the set whose final votes add up to what the district gained, and `clock.py` serves the
result (`data/election_night/arrivals_2019.csv`). The number of parishes agrees with the official one at
every time, the voters within 0.2%. Of the 3,136 rows, 999 were in at the first count and 649 are the only
set that fits; for the others it is the closest found, so another run can swap parishes of like size.

Largest error on the two big parties, in points:

| time | votes counted | count | uniform swing | regression | projection |
|---|---|---|---|---|---|
| 20:10 | 6% | 6.4 | 2.2 | 1.2 | 0.2 |
| 20:50 | 15% | 4.9 | 2.1 | 0.2 | 0.9 |
| 21:00 | 29% | 3.5 | 1.9 | 0.6 | 0.6 |
| 21:30 | 47% | 2.7 | 1.5 | 0.1 | 0.1 |
| 22:00 | 66% | 1.8 | 0.9 | 0.1 | 0.1 |
| 23:00 | 92% | 0.5 | 0.3 | 0.0 | 0.0 |

- The projection is never more than 0.9 points off, and has PS first in 99% of the draws from the first
  count on. From 20:50 to 21:00 the regression did better on the two big parties. From 20:50 to 21:20 the
  90% margins held for only 6 to 8 of the ten categories; outside that half hour they held for 7 to 10.
- There is no "1% counted" on a real night. The first official figures, just after 20:00 when the Azores
  close, already hold the villages: 952 parishes and 6% of the votes in 2019, 1,353 parishes and 9% in
  2025. The replays on the website start at 8%.
- Counts are taken back. At 22:25 a parish of Fafe was withdrawn for five minutes, and until 21:20 a
  typing error had 206 votes of PSD down as PNR's in Viseu. The live reader takes in both.

## On the night

`collect-data election-night` in estimador-data reads the official results parish by parish and keeps
`state.json`; `live.py` here projects from it each time the count moves and writes the page's files.

1. **Once the ballot is known** (weeks before): `--places` in estimador-data fetches the parishes and the
   ballot. `live --once` then says whether a party has no list that this code knows (`--list
   'PPD/PSD.IL=AD'`), and which official parishes are not on the map. It also stops at a coalition that
   would be counted among the other lists although a party's acronym is in its name: AD's changes from the
   mainland to the islands. Parties that stand together are given with `--joint IL=AD`, and the seats of
   each constituency with `--seats` when they change.
2. **In the days before**, the site. The live files need a public https folder that lets estimador.pt read
   them (CORS) and their `Date` header (`Access-Control-Expose-Headers: Date`: the page tells how old the
   figures are by the server's clock, not the reader's), sends an ETag and is not cached for more than a
   few seconds. Its address and the day of the vote go in estimador-web's `src/lib/config/live-night.ts`,
   and its host on `/privacidade`. By midnight before the eve: `HOMEPAGE = { mode: 'night' }` is online,
   `pt.estimador.nowcast` is stopped on the Mac and the social posts are held, because nothing new that
   comes from polls may be published until 20:00 on the day.
3. **On the day**, start both, and the copy to where the page reads (`--then './copy.sh'`, run after each
   write; one that takes over a minute is ended and left for the next). Nothing that comes from polls may
   be published from midnight before the eve of the vote until the last polls close, at 20:00 in Lisbon
   (Lei 10/2000, articles 1 and 10), so until then `live.json` only says when it opens.
4. **At 20:00** the televisions publish their exit polls: write their average in the `--exit-poll` file,
   with how far each may be off, and the projection takes it in. A slip in that file is reported and the
   projection goes on without it.
5. **During the night** nothing needs doing. A parish is left out, and named on the page, while its votes
   do not add up or are more than `STRANGE` = 4 standard deviations from what was expected of it. Of the
   15,409 parish results of the five nights four are; AD's votes typed under another list are in 97% of
   parishes, PS and CDU swapped in 54 to 85%. A parish withdrawn or corrected is taken as it now stands.
   Both programs carry on where they stopped if started again, and `live.py` refuses a `state.json` of
   another election. The reader goes on asking while the official site is down, and asks at a slower pace
   once it is told to. Both end by themselves two hours after the last change, once every parish is in.
6. **Afterwards** estimador-data's `log.jsonl` holds the minute each parish came in: the second real clock,
   after that of 2019.

The official map has 3,259 parishes since 2025, against the 3,092 used here: `parishes_2026.csv`
(`scripts/build_official_map.py`) says which one each belongs to, checked by the number of voters. A
parish that was split counts once all its parts are in.

**Rehearsed on 25 December 2026**, with a stand-in for the official site at twenty times the clock
(`rehearsal.py`, which gives the commands) and the page open throughout. An update takes 1 to 5 seconds.

| night | at first | 21:00 | 21:30 | end |
|---|---|---|---|---|
| 2019, at its own times | 0.4 at 1% | 0.8 at 15% | 0.5 at 43% | the official votes and seats |
| 2025, on the new map, five typing errors planted | 2.7 at 0.2% | 0.1 at 12% | 0.1 at 45% | the official votes and seats |

The figures are the largest error on the big parties, in points, and the share of the votes counted. In 2019
PS and AD had their final seats from 21:34 on. In 2025 none of the three big parties was more than 3 seats off
from 20:19 on, and all three were right from 21:46, but for one seat of the AD's at 22:32. The five planted
errors were caught, and let in once corrected. In the night of 2025 both programs were killed and started
again and the site stopped answering for eight minutes; the moments before that stayed on the page and the
count caught up. The rehearsals stopped the page twice: for a mean a hair outside its own margin, and for a
file whose time was behind the one before it. Both are corrected.

## What to keep in mind

- **The order of publication is simulated for every night but 2019.** Nobody kept the real one.
  `replay.order(…, "size")` (log of the roll plus noise of 0.9, the Azores an hour later) lands within half
  a point of the counts reported by the news in 2024 and 2025. An order fitted to the times of 2019 did no
  better on those reports. The next night will be recorded (see above).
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
- **"Other lists"** compete for seats with the largest of them. Its part of their votes is last time's in
  that constituency until the count says better, so JPP can win its seat in Madeira.

## Commands

```bash
python -m scripts.build_election_night_inputs          # parish traits, European and presidential votes
python -m src.election_night.learn                     # links.json, about 90 seconds
python -m src.election_night.replay --orders size --seeds 3 --jobs 3 --out outputs/night_replay.parquet
python -m src.election_night.export_web --web ../estimador-web --record outputs/night_replay.parquet
python -m src.election_night.export_web --draws outputs/night_2025.npz   # the national votes, draw by draw
python scripts/rebuild_count_2019.py <folder of UCI 513>   # the times of 2019, about 15 minutes on two cores
python scripts/build_official_map.py --state <state.json of January 2026>    # the 3,259 parishes of today
python -m src.election_night.live --state STATE --out OUT --date 2029-10-07 --polls nowcast.json
```

Before any count the same model gives the vote in each municipality: see `docs/municipalities.md`.
