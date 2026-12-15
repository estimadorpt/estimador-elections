# The nowcast with the Marktest list corrected, 15 December 2026

A test of this branch's changes to `data/marktest_polls.csv`, each read in the poll's own ERC deposit. Both runs use the live
configuration, the same seed and the same polls up to 14 December 2026. Nothing was exported.

- **List as live:** the list before this branch. Its draws are the live run's own.
- **List corrected:** all of the branch's changes together. Four polls that were in the list twice keep one row, the first
  scenario asked. Four rows have their figures or dates corrected, and five have their sample size corrected. One of the
  four rows had been dropped as an exit poll and now counts, so the polls go from 652 to 649.

No share moves by more than 0.04 points and no seat mean by 0.1. The changes are all in 2010 to 2023, before the last
election, so they reach today's numbers only through the pollsters' house effects.

### Runs

| run | polls | since May 2025 | max R-hat | min ESS | divergences | gate |
|---|---|---|---|---|---|---|
| list as live | 652 | 57 | 1.0050 | 1521 | 0 | passes |
| list corrected | 649 | 57 | 1.0055 | 1290 | 0 | passes |

### National shares, mean and 90% interval

| party | list as live | list corrected | difference | difference before polling error | its Monte Carlo error |
|---|---|---|---|---|---|
| PS | 29.8 (24.1 to 35.9) | 29.8 (24.1 to 35.8) | +0.00 | +0.00 | 0.02 |
| CH | 28.0 (22.2 to 34.3) | 28.0 (22.1 to 34.2) | -0.04 | -0.04 | 0.02 |
| AD | 25.4 (20.3 to 30.8) | 25.3 (20.4 to 30.8) | -0.02 | -0.01 | 0.01 |
| IL | 6.2 (4.6 to 8.2) | 6.2 (4.6 to 8.2) | +0.03 | +0.03 | 0.01 |
| L | 4.0 (2.8 to 5.4) | 4.1 (2.9 to 5.4) | +0.02 | +0.02 | 0.01 |
| CDU | 3.0 (2.2 to 3.8) | 3.0 (2.2 to 3.8) | +0.00 | +0.00 | 0.00 |
| BE | 2.1 (1.5 to 2.9) | 2.1 (1.5 to 2.9) | -0.00 | -0.00 | 0.00 |
| PAN | 1.5 (1.0 to 2.0) | 1.5 (1.0 to 2.0) | -0.00 | -0.00 | 0.00 |

### Seats, mean and 90% HDI

| party | list as live | list corrected | difference |
|---|---|---|---|
| PS | 75.8 (57 to 90) | 75.7 (57 to 90) | -0.0 |
| CH | 71.0 (54 to 86) | 70.9 (54 to 86) | -0.0 |
| AD | 63.7 (48 to 77) | 63.7 (49 to 78) | +0.0 |
| IL | 9.7 (6 to 13) | 9.7 (6 to 13) | +0.0 |
| L | 5.2 (3 to 7) | 5.2 (3 to 7) | -0.0 |
| CDU | 2.8 (2 to 4) | 2.8 (2 to 4) | -0.0 |
| BE | 1.3 (0 to 2) | 1.3 (0 to 2) | +0.0 |
| PAN | 0.6 (0 to 1) | 0.6 (0 to 1) | +0.0 |

### P(most seats)

| party | list as live | list corrected | difference, pp | its Monte Carlo error |
|---|---|---|---|---|
| PS | 53.0% | 52.7% | -0.2 | 1.3 |
| CH | 32.7% | 33.4% | +0.7 | 1.4 |
| AD | 11.8% | 11.7% | -0.1 | 1.1 |
| tie for first | 2.5% | 2.2% | -0.3 |  |

### House effects that moved by 0.1 points or more

In points at the latest national shares. 5 of 96; the median move is 0.01 and the largest 0.21.

| pollster | party | list as live | list corrected | move | posterior sd |
|---|---|---|---|---|---|
| Euroexpansão | AD | +1.44 | +1.65 | +0.21 | 1.26 |
| Marktest | AD | -0.15 | -0.28 | -0.13 | 0.84 |
| Marktest | PS | -0.90 | -0.77 | +0.13 | 0.95 |
| Euroexpansão | PS | -1.02 | -1.14 | -0.12 | 1.15 |
| Euroexpansão | CH | +0.17 | +0.05 | -0.12 | 1.96 |
