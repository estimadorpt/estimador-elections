"""How much switching people forget: the prior of model.py, calculated from every study found.

    python -m src.vote_transfers.memory_prior

Each study asked the same people twice, so it knows how many switched and how many said so later. The share
hidden is 1 - said / switched. On the logit scale it is a common mean, plus what is particular to a country, to an
occasion and to the study's sample. The model needs Portugal on a new occasion, so its prior is that prediction.

- Portugal, 2005 to 2006: ICS, *Eleições Legislativas 2005* and its second wave (hdl 10400.20/2058 and 2107,
  CC BY 4.0). Our count of the people who named a party both times and, in 2006, the party they felt closest to.
  Read in four ways, equally likely: with and without the people whose identity between waves is in doubt, and
  taking the steady voters who later named another party as errors of memory or of the first answer.
- Germany, 1998, 2002 and 2005, west and east: Schoen (2009), table 5.
- Belgium, 2009 to 2014: Democratic Audit (LSE eprint 63437). The number of people is not given; 1,000 is assumed.
- Norway: Waldahl and Aardal (1982, 2000), from the text: about 40% of the changers and just under 10% of the steady
  voters were wrong a few years later. The error is our guess.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

# Steady and said so; steady and later named another party; switched and named the new party, the old one, a third.
ICS = {"everybody": (236, 8, 35, 23, 2), "identity sure": (220, 7, 24, 22, 2)}
GERMANY = [  # switching said, switching found, people
    (0.21, 0.32, 592),
    (0.23, 0.34, 775),
    (0.28, 0.46, 507),
    (0.32, 0.42, 773),
    (0.28, 0.49, 398),
    (0.32, 0.63, 168),
]
BELGIUM = [(0.30, 0.44, 1000)]
# 40% of changers wrong, nine in ten of them towards today's party; 7% of the steady, where 35 of 100 change.
NORWAY, NORWAY_SD = 0.36 - 0.07 * 0.65 / 0.35, 0.35
WEIGHTING = 1.3  # an interview counts for a little less than one
SD_MEAN, SD_COUNTRY, SD_OCCASION = 1.5, 0.5, 0.5  # priors: the mean around even odds of a third, the rest half-normal

Study = Tuple[float, float]  # the logit of the share hidden, and its error


def _logit(p):
    return np.log(p / (1 - p))


def _published(said: float, found: float, people: int) -> Study:
    hidden = 1 - said / found
    error = np.sqrt(WEIGHTING * ((1 - said) / (people * said) + (1 - found) / (people * found)))
    return _logit(hidden), error / hidden


def _counted(counts, first_answer_errs: bool, draws: int = 40000, seed: int = 1) -> Study:
    p = np.random.default_rng(seed).dirichlet(np.array(counts) + 0.5, draws)
    said, found = p[:, 1] + p[:, 3] + p[:, 4], p[:, 2:].sum(1)
    if first_answer_errs:
        found = found - p[:, 1]
    hidden = 1 - said / found
    inside = _logit(hidden[(hidden > 0.02) & (hidden < 0.98)])
    return float(_logit(np.median(hidden))), float(inside.std())


def predict(countries: List[List[Study]]) -> Study:
    """The first country on a new occasion, over a grid of how much countries and occasions differ."""
    y, error = np.array([s for studies in countries for s in studies]).T
    country = np.repeat(np.arange(len(countries)), [len(studies) for studies in countries])
    same, start = country[:, None] == country[None], _logit(1 / 3)
    grid = np.linspace(0.02, 1.6, 24)
    log_weight, mean, var = [], [], []
    for between in grid:
        for occasion in grid:
            cov = np.diag(error**2 + occasion**2) + between**2 * same + SD_MEAN**2
            gain = np.linalg.solve(cov, SD_MEAN**2 + between**2 * (country == 0))
            miss = y - start
            log_weight.append(
                -0.5 * (np.linalg.slogdet(cov)[1] + miss @ np.linalg.solve(cov, miss))
                - 0.5 * ((between / SD_COUNTRY) ** 2 + (occasion / SD_OCCASION) ** 2)
            )
            mean.append(start + gain @ miss)
            var.append(SD_MEAN**2 + between**2 + occasion**2 - gain @ (SD_MEAN**2 + between**2 * (country == 0)))
    weight, mean, var = np.exp(np.array(log_weight) - max(log_weight)), np.array(mean), np.array(var)
    weight /= weight.sum()
    middle = weight @ mean
    return float(middle), float(np.sqrt(weight @ (var + (mean - middle) ** 2)))


def forgetting() -> Study:
    """The centre and the spread, on the logit scale, of the share of switchers who forget in Portugal."""
    others = [[_published(*s) for s in GERMANY], [_published(*s) for s in BELGIUM], [(_logit(NORWAY), NORWAY_SD)]]
    readings = [predict([[_counted(c, e)], *others]) for c in ICS.values() for e in (False, True)]
    mean, sd = np.array(readings).T
    return float(mean.mean()), float(np.sqrt((sd**2 + (mean - mean.mean()) ** 2).mean()))


if __name__ == "__main__":
    loc, scale = forgetting()
    low, middle, high = (100 / (1 + np.exp(-loc - z * scale)) for z in (-1.645, 0, 1.645))
    print(f"FORGET_LOC, FORGET_SCALE = {loc:.2f}, {scale:.2f}")
    print(f"{middle:.0f}% of switchers forget; nine times in ten between {low:.0f}% and {high:.0f}%")
