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

- **Safe**: the same party wins the seat in at least nine of ten possible results. The rest are open.
- **Where each seat goes**: of all the ways to fill every district and give every party its national number,
  the one with the highest sum of chances (estimador-web `src/lib/nowcast-seats.ts`). With the run of 22
  December three seats go to a party that is not the likeliest there, so that the country adds up.
- The four seats abroad follow the 2024 and 2025 results, half each, as in the national estimate.

## The last five elections

`python -m src.evaluation.district_seats RUN` repeats this in ten seconds: 2015 to 2025, 7, 28 and 56 days
before the vote, the live district step, national shares from the quick model.

Said and won, over the 15 cases:

| chance | seats | said | won |
|---|---|---|---|
| under 10% | 2,083 | 1.8% | 1.6% |
| 10 to 30% | 535 | 19% | 18.5% |
| 30 to 50% | 375 | 39.9% | 37.1% |
| 50 to 70% | 380 | 60.2% | 59.7% |
| 70 to 90% | 428 | 80.3% | 82.0% |
| 90% and over | 2,553 | 99.0% | 99.4% |

So a seat called safe was won in 994 of 1,000. A night had 170 safe seats of the 226 at home, and 56 open.
On 22 December 2026 the estimate has 179 safe and 47 open.

Seats that went to another party than the one named, mean of the 15 cases:

| | seats |
|---|---|
| the same as last time | 30.4 |
| each district's most frequent result (the page until now) | 18.1 |
| the likeliest seats, district by district | 17.3 |
| the likeliest seats that add up to the country (the page now) | 17.5 |
| from the national estimate alone | 14.7 |

Adding up costs nothing. Most of what is misplaced comes from the national vote: districts add three seats.
