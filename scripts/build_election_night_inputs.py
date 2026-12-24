"""Write the two input files of the election night projection (src/election_night).

    python scripts/build_election_night_inputs.py \
        --microsynthesis ~/code/estimador-microsynthesis \
        --web ~/code/estimador-web \
        --data ~/code/estimador-data \
        --presidential-2026 ~/code/llm-presidential-test/results_2026_r1_municipio.csv

`data/election_night/parish_traits.parquet`: one row a parish of the 2013 to 2025 map (3,092,
CAOP 2021), with its position and its census traits, as shares of the people or homes they are
counted over (INE, Censos 2021, CC BY 4.0, from the constraint tables of the synthetic population).

`data/election_night/between_elections.parquet`: the European and presidential elections held
between two legislative ones, by parish, as votes for each of this model's categories. A
presidential candidate stands for the party that backed them (`BETWEEN`). The first round of January
2026 is there by municipality, from the official results, and only for André Ventura.

`data/election_night/adult_citizens.csv`: Portuguese citizens aged 18 or over living in each
municipality (Censos 2021). The census tables have the ages 15 to 19 together and foreigners of all
ages, so three fifths of the first and 13% of the second are taken as minors.

All are committed, so the projection runs without the other repositories. Run this again only
when a source changes.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data", "election_night"
)
MIN_NATIONAL_SHARE = (
    0.01  # a census category held by fewer people than this is left out
)

# table file, prefix of its columns
TABLES = [
    ("person_sex_age15_educ_2021", "edu"),
    ("person_sex_nationality_group_2021", "nat"),
    ("person_religion15_group_2021", "rel"),
    ("household_hh_tenure_2021", "ten"),
    ("household_hh_size_2021", "hh"),
    ("person_sex_age15_labour_2021", "lab"),
    ("person_sex_age12_marital_2021", "mar"),
    ("person_employed_sex_occupation_2021", "occ"),
    ("person_employed_sex_industry_2021", "ind"),
    ("person_employed_sex_sector_sitprof_2021", "sec"),
]
AGES = [
    (0, 15, "a0"),
    (15, 30, "a15"),
    (30, 45, "a30"),
    (45, 65, "a45"),
    (65, 75, "a65"),
    (75, 200, "a75"),
]

BETWEEN = {
    "europeias_2014": {
        "PS": "PS",
        "PPD/PSD.CDS-PP": "AD",
        "PCP-PEV": "CDU",
        "B.E.": "BE",
        "L": "L",
        "PAN": "PAN",
    },
    "presidenciais_2016": {
        "Marcelo Rebelo de Sousa": "AD",
        "Marisa Matias": "BE",
        "Edgar Silva": "CDU",
    },
    "europeias_2019": {
        "PS": "PS",
        "PPD/PSD": "AD",
        "CDS-PP": "AD",
        "B.E.": "BE",
        "PAN": "PAN",
        "PCP-PEV": "CDU",
        "IL": "IL",
        "L": "L",
        "PPM.PPV/CDC": "CH",  # Chega ran inside the Basta coalition
    },
    "presidenciais_2021": {
        "André Ventura": "CH",
        "Marisa Matias": "BE",
        "Tiago Mayan Gonçalves": "IL",
        "João Ferreira": "CDU",
    },
    "europeias_2024": {
        "PPD/PSD.CDS-PP.PPM": "AD",
        "PS": "PS",
        "IL": "IL",
        "CH": "CH",
        "B.E.": "BE",
        "L": "L",
        "PAN": "PAN",
        "PCP-PEV": "CDU",
    },
}
META = {
    "territory_code",
    "territory_name",
    "number_voters",
    "percentage_voters",
    "subscribed_voters",
    "null_votes",
    "blank_votes",
}


def census_traits(folder: str) -> pd.DataFrame:
    """Shares of people or homes in each census category, by parish, and the population."""

    def table(name: str, by: str) -> pd.DataFrame:
        d = pd.read_parquet(os.path.join(folder, f"{name}.parquet"))
        return d.groupby(["freguesia", by]).value.sum().unstack(by).fillna(0)

    first = pd.read_parquet(os.path.join(folder, "person_sex_age5_2021.parquet"))
    age = table("person_sex_age5_2021", next(c for c in first.columns if "age" in c))
    people = age.sum(axis=1)
    start = {
        c: int(str(c).split()[0]) if str(c).split()[0].isdigit() else 0
        for c in age.columns
    }
    traits = {
        name: age[[c for c in age.columns if lo <= start[c] < hi]].sum(axis=1) / people
        for lo, hi, name in AGES
    }
    for name, prefix in TABLES:
        columns = pd.read_parquet(os.path.join(folder, f"{name}.parquet")).columns
        for by in [
            c
            for c in columns
            if c not in ("freguesia", "sex", "value") and "age" not in c
        ]:
            d = table(name, by)
            total, national = d.sum(axis=1).clip(lower=1), d.sum() / d.values.sum()
            for k in d.columns:
                if national[k] >= MIN_NATIONAL_SHARE:
                    traits[f"{prefix}:{k}"] = d[k] / total
    out = pd.DataFrame(traits).replace([np.inf, -np.inf], 0).fillna(0)
    out["population"] = people
    return out


def adult_citizens(folder: str) -> pd.DataFrame:
    def table(name: str, by: str) -> pd.DataFrame:
        d = pd.read_parquet(os.path.join(folder, f"{name}.parquet"))
        return d.groupby(["freguesia", by]).value.sum().unstack(by).fillna(0)

    age = table("person_sex_age15_educ_2021", "age_15grp")
    foreign = table("person_sex_nationality_group_2021", "nationality_group")["Foreign"]
    adults = age.sum(axis=1) - 0.6 * age["15 - 19 anos"] - 0.87 * foreign
    out = adults.groupby(adults.index.str[:4]).sum().round().astype(int)
    return out.rename_axis("code").reset_index(name="adults")


def places(web: str) -> pd.DataFrame:
    path = sorted(
        glob.glob(os.path.join(web, "public/data/population/v*/places.json"))
    )[-1]
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)["parishes"]
    d = pd.DataFrame(
        [(r[0], r[1], r[7], r[8]) for r in rows], columns=["code", "name", "lat", "lon"]
    )
    return d.set_index("code")


def between(folder: str, presidential_2026: str) -> pd.DataFrame:
    r = pd.read_csv(presidential_2026)
    r["code"] = r.municipio.astype(str).str.zfill(6).str[:4]
    ventura = r[r.candidate == "André Ventura"]
    parts = [
        pd.DataFrame(
            {
                "election": "presidenciais_2026",
                "code": ventura.code,
                "CH": ventura.votes.astype(float),
                "votes": ventura.voters.astype(float),
            }
        )
    ]
    for election, names in BETWEEN.items():
        d = pd.read_parquet(os.path.join(folder, f"{election}.parquet")).rename(
            columns={"territory_code": "code"}
        )
        d["code"] = d.code.str.replace("LOCAL-", "")
        lists = [c for c in d.columns if c not in META | {"code"}]
        votes = d[lists].fillna(0).astype(float)
        out = pd.DataFrame({"election": election, "code": d.code})
        for column, party in names.items():
            out[party] = out.get(party, 0) + votes[column]
        out["votes"] = (
            votes.sum(axis=1) + d.null_votes.fillna(0) + d.blank_votes.fillna(0)
        )
        parts.append(out)
    d = pd.concat(parts[1:] + parts[:1], ignore_index=True)
    order = [
        "election",
        "code",
        "AD",
        "PS",
        "CH",
        "IL",
        "L",
        "CDU",
        "BE",
        "PAN",
        "votes",
    ]
    return d[order].astype({c: "float32" for c in order[2:]})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--microsynthesis", required=True)
    p.add_argument("--web", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--presidential-2026", required=True)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    census = os.path.join(a.microsynthesis, "data/interim/constraints/ine")
    traits = census_traits(census)
    adult_citizens(census).to_csv(os.path.join(OUT, "adult_citizens.csv"), index=False)
    where = places(a.web)
    d = where.join(traits, how="inner")
    if len(d) != len(where):
        raise SystemExit(f"{len(where) - len(d)} parishes have no census row")
    numbers = [c for c in d.columns if c not in ("name", "population")]
    d[numbers] = d[numbers].round(5).astype("float32")
    d["population"] = d.population.astype("int32")
    d.reset_index().to_parquet(
        os.path.join(OUT, "parish_traits.parquet"), compression="zstd", index=False
    )
    b = between(os.path.join(a.data, "data/parquet"), a.presidential_2026)
    b.to_parquet(
        os.path.join(OUT, "between_elections.parquet"), compression="zstd", index=False
    )
    print(
        f"{len(d)} parishes, {d.shape[1]} columns; {len(b)} rows of elections in between"
    )


if __name__ == "__main__":
    main()
