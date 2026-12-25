# The vote in each municipality

`src/election_night/municipalities.py` takes the live estimate of the country to the 308 municipalities.
It is the election night model with nothing counted yet, written in December 2026. The website shows it
at `/eleicoes/proximas-legislativas/concelhos` and `/eleicoes/concelho/<name>`.

## How it works

1. **The country.** The draws of the live estimate (shares among the eight parties). Other lists, and
   blank and null votes, stay where they were at the last election, give or take a third. All shares are
   of all votes cast, as in the official results, so they are a little lower than on the live page.
2. **The rule.** For every draw, each parish gets its last result moved to the country's new shares: a
   falling party loses in proportion everywhere, a rising one gains half in proportion and half evenly.
   Chega's part also carries a quarter of how each parish voted for André Ventura in January 2026
   against what its 2025 vote suggested.
3. **What no poll can see.** How a place departs from the rule is drawn with the links of the election
   night (`covariance.py`): shared with neighbours, the district, places like it. The variances are the
   ones past elections gave, with nothing added, and the departures add up to zero over the country.
4. **Out come** the mean share, the 90% margin and the chance of coming first of each party in each
   municipality, and how many municipalities each party would win.

## What the replays show

`python -m src.election_night.municipalities --check`. Five elections, polls as they stood two days
before, links learned from earlier elections only.

| election | error, points | inside the 90% margin | right winner | same winner as last time |
|---|---|---|---|---|
| 2015 | 2.7 | 88% | 86% | 67% |
| 2019 | 1.3 | 99% | 94% | 77% |
| 2022 | 3.5 | 77% | 76% | 81% |
| 2024 | 2.0 | 96% | 87% | 66% |
| 2025 | 2.7 | 94% | 78% | 64% |
| mean | 2.4 | 91% | 84% | 71% |

`error` is the mean distance to the result of the parties above 5% in each municipality. Chances came
true as often as they said:

| chance given to the favourite | places | came first |
|---|---|---|
| 50 to 60% | 163 | 54% |
| 60 to 70% | 186 | 69% |
| 70 to 80% | 190 | 78% |
| 80 to 90% | 237 | 84% |
| 90 to 97% | 261 | 95% |
| over 97% | 472 | 100% |

With the country's result known, the rule alone is 1.6 points off on average (uniform swing 2.0, the
last result 5.5). The European elections of 2014 and 2019 and Ventura's vote of 2021 cut that error the
most.

## What to keep in mind

- **Most of the error is the polls'.** In 2022 they missed the PS majority, and the estimate named the
  right winner in only 3% of the places that changed hands. A miss like that moves every municipality.
- **How many municipalities a party would win is very uncertain**, because close places fall together:
  today's 90% margin for the PS goes from 24 to 229.
- **A place's last surprise says nothing about its next one.** Tested on four pairs of elections: the
  slopes change sign. So no local momentum is used.
- **JPP** stands for "other lists" in Madeira, with the part of their votes it had last time in each
  municipality. No poll measures it, so it keeps its last share there, with a 90% margin of about 4
  points either way: from 2015 to 2025 its share moved by 2.2 points with the region and by 1.1 more in
  each place (`HOME_LIST_SD`; margins of that size, each election left out in turn, held 100%, 100%,
  80% and 70% of its results, so they may be a little narrow). Until 25 December 2026 it moved with the
  small lists of the whole country, which gave it 3 to 38% in Santa Cruz.
- **Local lists and local candidates** cannot be seen. Ventura's vote in Penamacor, where his opponent
  António José Seguro comes from, lowers Chega there by about three points.

## Files

- `legislative-nowcast/municipalities.json`: today's estimate, written by the daily job with the rest
  (`src/export_nowcast_web.py`), or by hand with `python -m src.election_night.municipalities --web …`.
- `municipalities/<address>.json` (`viana-do-castelo.json`) and `index.json`: results since 2009 and the
  list that came first each time, the parishes in 2025, turnout over the roll and over the adult
  citizens who live there, the municipalities with the most similar inhabitants, and how far the vote
  is from what the inhabitants suggest. Written by `python -m src.election_night.municipality_files
  --web …` after an election or a census. Shares add the PSD and the CDS as AD in every year; who came
  first is read from the lists as they stood (in 2009 the PS won with the two apart), and two lists with
  the same votes are written "AD=PS": it happened in Nordeste in 2009, in Crato in 2011 and in ten
  parishes in 2025. JPP has its own shares in the ten municipalities where it had 5% or more (`other`).
