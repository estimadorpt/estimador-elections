"""Write data/parish_census_components.csv: eight components of 26 census shares for each mainland parish.

The shares are those of the synthetic population that estimador.pt publishes (Censos 2021), read from a
checkout of estimador-web:

    pixi run python scripts/parish_census.py ../estimador-web/public/data/population/v1.2.0/parish
"""

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.vote_transfers.parish_model import CENSUS  # noqa: E402
from src.vote_transfers.results import parish_pair  # noqa: E402

COMPONENTS = 8
# question: the groups of answers whose share is taken
SHARES = {
    "education": [("1",), ("3",), ("5",)],
    "employment": [("11",), ("12",)],
    "household_size": [("1",), ("4", "5")],
    "nationality": [("Foreign",)],
    "marital": [("2",)],
    "income_source": [("1",), ("2",)],
    "lived_abroad": [("1",)],
    "sitprof": [("1",), ("2",)],
    "occupation": [("2",), ("6",), ("7", "8")],
    "industry": [("A",), ("C",), ("F",)],
    "work_place": [("4",)],
    "transport": [("02",)],
    "tenure": [("1",)],
    "birthplace": [("1",)],
}


def first_age(band: str) -> int:
    return int("".join(c for c in band.split("-")[0].split("e")[0] if c.isdigit()) or 0)


def shares(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        answers = json.load(f)["responses"]
    ages = [(first_age(c[0][0]), c[1]) for c in answers["age"]["cells"]]
    out = [sum(s for a, s in ages if a >= 65), sum(s for a, s in ages if 15 <= a < 35)]
    for question, groups in SHARES.items():
        cells = answers[question]["cells"]
        out += [sum(c[1] for c in cells if c[0][0] in group) for group in groups]
    return out


def main(folder: str) -> None:
    codes = [str(c) for c in parish_pair(2024, 2025)[0]]
    x = np.array([shares(os.path.join(folder, f"{c}.json")) for c in codes])
    x = np.log((x + 0.005) / (1.005 - x))
    x = (x - x.mean(0)) / x.std(0)
    u, s, v = np.linalg.svd(x, full_matrices=False)
    u = u * np.sign(v[np.arange(len(v)), np.abs(v).argmax(1)])  # the sign of a component is arbitrary: fix it
    print(f"{len(codes)} parishes, {x.shape[1]} shares; {(s[:COMPONENTS]**2).sum() / (s**2).sum():.0%} kept")
    with open(CENSUS, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["code"] + [f"c{i + 1}" for i in range(COMPONENTS)])
        w.writerows([c] + [f"{z:.4f}" for z in row] for c, row in zip(codes, u[:, :COMPONENTS] * np.sqrt(len(x))))


if __name__ == "__main__":
    main(sys.argv[1])
