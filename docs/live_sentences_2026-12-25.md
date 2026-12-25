# What moved, and how far a majority is (25 Dec 2026)

Two sentences of the live estimate are written by rule, from figures the site already publishes. The rules are
in estimador-web `src/lib/nowcast-moves.ts`. This note says how they were tried on the past.

`python -m src.evaluation.live_sentences RUN` repeats all of it in a minute.

## "Chega rose by almost 4 points in the polls over the last six months"

The polls page heads its chart with the largest change of the last six months, and says under it whether
anything changed in the last three. A change is named only when it is a point or more and larger than its 90%
margin, worked out from the published bands of the two weeks as if they had nothing in common.

**Tried on 154 dates**, every four weeks from January 2010 to September 2026, from three months after each
election, with the polls whose fieldwork had ended by then. The shares and their margins come from the quick
model (`src/models/poll_rw_fast.py`), with the variances of the run of 22 December 2026.

| | three months | six months |
|---|---|---|
| changes named | 51 | 146 |

Each of these 197 changes was then read again over the same weeks, with every later poll and result in:

- none had turned round;
- 6 were less than half the size first said;
- the mean size went from 3.14 points to 3.11.

This says that the sentence describes the past well. It does not say that a party will go on rising. With the
leans measured against every firm, as in the run of 22 December, the rule names 193 changes, with the same
none turned round and 6 under half.

**The margin.** The two weeks share the pollsters' leans, so the true margin of a change is a little narrower
than the one worked out from two bands. In the 76 pairs of weeks since May 2025 that are three or six months
apart, the run's own draws, which hold both weeks at once, name 98 changes. The rule names 91 of them and no
other.

**One month was dropped.** On an earlier test of 150 dates with the same rule, a line on the last month had
something to say on one date.

## "PS leads but is still about 16 points short of a majority"

The seats page says how many points of the national vote the party in front needs for 116 seats, and how many
seats a point is worth. Its share goes up, the others give way in proportion, and the seats follow the live
estimate's swing from the last election's map, half proportional and half additive.

**Tried on the seven elections from 2009 to 2025.** Each one's winner gets the votes it really had, on the map
of every other one: 42 cases, for the 226 seats at home. The swing misses its seats by 1.1 on average and by 3
at worst. Where the winner gains 10 points or more, as the party in front would have to (14 cases), it misses
by 0.9 on average and by 2 at worst.

Seats said less seats won:

| map of | 2009 | 2011 | 2015 | 2019 | 2022 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|
| 2009 | | −2 | 2 | 0 | 0 | 1 | −1 |
| 2011 | 0 | | 1 | 0 | −1 | 3 | 2 |
| 2015 | −1 | 2 | | 2 | 3 | −2 | −2 |
| 2019 | 1 | −1 | 0 | | 1 | −1 | 0 |
| 2022 | −2 | −1 | 0 | 1 | | −2 | 2 |
| 2024 | 0 | 1 | 0 | 1 | 1 | | −1 |
| 2025 | −1 | 0 | 2 | −1 | 1 | 2 | |

At two or three seats a point, 3 seats are about a point of votes, so the site rounds the distance to a whole
point. How the other parties share the rest matters more than the map: the sentence keeps them in today's
proportions.
