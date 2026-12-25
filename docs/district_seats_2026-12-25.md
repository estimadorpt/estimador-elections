# Which seats are safe, and where each one goes (25 Dec 2026)

The Círculos page used to print each district's single most frequent result. In Lisboa, with 48 seats, that
result comes up in fewer than one draw in a hundred, and the 20 districts did not add up to the national
estimate.
It now shows every seat: safe or open, and in which district.

## What the export writes

`district_forecast.json` carries, for each district, its `seats` and `at_least`: for each party, how often
it elects at least one, two, three... deputies there, over the run's own draws. The chances of a district
add up to its seats, because every draw fills them. If this step fails the estimate goes out without it
and the page keeps its old table.

## What the site does with it

- **Safe**: the same party wins the seat in at least 95 of 100 possible results, the low end of its 90%
  margin. The rest are open.
- **Where each seat goes**: of all the ways to fill every district and give every party its national number,
  the one with the highest sum of chances (estimador-web `src/lib/nowcast-seats.ts`). With the run of 22
  December two seats go to a party that is not the likeliest there, so that the country adds up: the fifth of
  Chega in Aveiro (54%, against 59% for the sixth of the AD) and the first of the CDU in Porto (40%, against
  46% for the twelfth of the AD).
- The four seats abroad follow the 2024 and 2025 results, half each, as in the national estimate.

## The last five elections

`python -m src.evaluation.district_seats RUN` repeats this in ten seconds: 2015 to 2025, 7, 28 and 56 days
before the vote, the live district step (with the elections held in between) and national shares from the
quick model.

Said and won, over the 15 cases:

| chance | seats | said | won |
|---|---|---|---|
| under 5% | 1,790 | 1.0% | 0.6% |
| 5 to 20% | 563 | 11.2% | 9.6% |
| 20 to 35% | 327 | 27.1% | 24.5% |
| 35 to 50% | 272 | 42.8% | 41.2% |
| 50 to 65% | 275 | 57.4% | 59.6% |
| 65 to 80% | 293 | 72.5% | 72.0% |
| 80 to 95% | 414 | 88.4% | 90.8% |
| 95% and over | 2,379 | 99.6% | 100% |

The party named won every one of the seats called safe, 159 a night of the 226 at home. The 15 cases are only
five nights, so this says that the rule is careful, not that it cannot fail. On 22 December 2026 the estimate
has 170 safe and 56 open.

Seats that went to another party than the one named, mean of the 15 cases:

| | seats |
|---|---|
| the same as last time | 30.2 |
| each district's most frequent result (the page until now) | 17.3 |
| the likeliest seats, district by district | 16.3 |
| the likeliest seats that add up to the country (the page now) | 16.5 |
| from the national estimate alone | 14.3 |

Adding up costs nothing. Most of what is misplaced comes from the national vote: districts add two seats.

## The votes of 2009 and 2011

The loader gave a parish its district from a table of today's 3,092 parishes. The files of 2009 and 2011 have
4,260, so the votes of the 2,063 merged in 2013, half the country's, were left out of every total by district
or municipality (not of the national ones, which the live model reads). `fill_from_codes`
(`src/data/multi_level_loaders.py`) now reads the district and the municipality from each parish's own code,
and `tests/test_old_parishes.py` holds the totals. The figures above use the complete votes.
