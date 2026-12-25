"""The vote-transfer tables: totals exact, truths recovered, and wrong inputs refused.

Every figure here is invented. The surveys' tables come from unpublished breakdowns and never enter
this repository."""

import json

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from src.vote_transfers import CATEGORIES, OTHER, PARTIES
from src.vote_transfers import nowcast as nc
from src.vote_transfers import pairs
from src.vote_transfers import polls_and_parishes as pp
from src.vote_transfers.model import Survey, TransferModel, recall
from src.vote_transfers.night import fit_totals
from src.vote_transfers.night import main as night_main
from src.vote_transfers.night import night_draws, read_projection
from src.vote_transfers.results import national_result, parish_pair, parish_results
from src.vote_transfers.tables import COLUMNS, read_tables

K = len(CATEGORIES)
ROWS = np.array([0.24, 0.22, 0.12, 0.05, 0.03, 0.03, 0.03, 0.02, 0.05, 0.21])
COLS = np.array([0.22, 0.17, 0.17, 0.04, 0.03, 0.02, 0.02, 0.01, 0.05, 0.27])


def _truth(seed=0):
    rng = np.random.default_rng(seed)
    return fit_totals(np.exp(np.eye(K) * 3 + rng.normal(0, 0.5, (K, K))), ROWS / ROWS.sum(), COLS / COLS.sum())


def _surveys(table, forget, n=40000, houses=("A", "B", "C")):
    rng = np.random.default_rng(1)
    seen = np.array(recall(table, forget, K - 1))
    counts = lambda: rng.multinomial(n, (seen / seen.sum()).ravel()).reshape(K, K).astype(float)
    return [Survey(h, h, counts(), np.eye(K), np.eye(K)) for h in houses]


def _misplaced(a, b):
    return 50 * np.abs(a - b).sum()


def test_forgetting_hides_switches_between_parties_only():
    table = _truth()
    seen = np.array(recall(table, 0.4, K - 1))
    np.testing.assert_allclose(seen.sum(0), table.sum(0), atol=1e-9)  # today's vote is not misremembered
    np.testing.assert_allclose(seen[:, K - 1], table[:, K - 1], atol=1e-9)
    np.testing.assert_allclose(seen[K - 1], table[K - 1], atol=1e-9)
    assert seen[0, 1] == pytest.approx(0.6 * table[0, 1])


def test_the_fit_keeps_both_totals_and_finds_the_table():
    table = _truth()
    model = TransferModel(_surveys(table, 0.30), ROWS, COLS, K - 1).fit()
    np.testing.assert_allclose(model.table.sum(1), ROWS / ROWS.sum(), atol=1e-6)
    np.testing.assert_allclose(model.table.sum(0), COLS / COLS.sum(), atol=1e-6)
    assert _misplaced(model.table, table) < 3.5
    without = TransferModel(_surveys(table, 0.30), ROWS, COLS, K - 1, memory=False).fit()
    assert _misplaced(without.table, table) > _misplaced(model.table, table)


def test_without_forgetting_the_plain_reading_is_right():
    table = _truth()
    model = TransferModel(_surveys(table, 0.0), ROWS, COLS, K - 1, memory=False).fit()
    assert _misplaced(model.table, table) < 1.5
    draws = model.draws(200)
    np.testing.assert_allclose(draws.sum(2), np.repeat((ROWS / ROWS.sum())[None], 200, 0), atol=1e-5)


def test_a_survey_says_which_way_its_shares_add():
    with pytest.raises(ValueError, match="not row or col"):
        Survey("t", "A", np.ones((2, 2)), np.eye(2), np.eye(2), "column")


def test_links_fitted_to_new_totals():
    table = _truth()
    np.testing.assert_allclose(fit_totals(table, table.sum(1), table.sum(0)), table, atol=1e-9)
    rows = np.array([table.sum(1), table.sum(1)[::-1]]) * 1000
    cols = np.array([table.sum(0), table.sum(0)[::-1]]) * 1000
    out = fit_totals(table, rows, cols)
    np.testing.assert_allclose(out.sum(2), rows, rtol=1e-5)
    np.testing.assert_allclose(out.sum(1), cols, rtol=1e-5)
    with pytest.raises(ValueError, match="same people"):
        fit_totals(table, rows, 2 * cols)


def test_the_night_holds_the_projection_of_each_draw():
    votes = np.random.default_rng(0).dirichlet(COLS * 400, 50)
    out = night_draws(_truth(), ROWS, votes)
    np.testing.assert_allclose(out.sum(1), votes, atol=1e-6)
    share = out[:, 0, 0] / out[:, 0].sum(1)
    assert share.std() > 0.02  # the links' own doubt is in the draws


def _places(k=3, towns=8, each=10, seed=3):
    """Parishes whose voters move by municipality and by one census trait, and the true table."""
    rng = np.random.default_rng(seed)
    town = np.repeat(np.arange(towns), each)
    traits = rng.normal(size=(len(town), 3))
    links = np.eye(k) * 2.5 + rng.normal(0, 0.4, (k, k)) + rng.normal(0, 0.3, (towns, 1, k))[town]
    links = np.exp(links + 0.3 * traits[:, :1, None] * rng.normal(size=(k, k)))
    earlier = 3000 * rng.dirichlet(np.arange(k, 0, -1) * 4.0, len(town)) + 1
    tables = links / links.sum(2, keepdims=True) * earlier[:, :, None]
    return earlier, tables.sum(1), town, traits, tables.sum(0) / tables.sum()


def _polls(truth, seed=5, size=1000):
    """Two houses, two surveys each, with a lean per house and 30% of switchers who forget."""
    rng, k, out = np.random.default_rng(seed), len(truth), []
    said = np.array(recall(jnp.array(truth), 0.3, k - 1))
    for house in "AB":
        lean = np.exp(rng.normal(0, 0.12, (k, 1)) + rng.normal(0, 0.12, (1, k)))
        for wave in range(2):
            counts = rng.multinomial(size, (said * lean / (said * lean).sum()).ravel()).reshape(k, k)
            out.append(Survey(f"{house}{wave}", house, counts.astype(float), np.eye(k), np.eye(k)))
    return out


def test_surveys_and_parishes_give_one_table_on_exact_totals():
    earlier, later, town, traits, truth = _places()
    surveys = _polls(truth)
    table, draws = pp.fit(surveys, earlier, later, town, traits, warmup=200, draws=150)
    rows, cols = earlier.sum(0) / earlier.sum(), later.sum(0) / later.sum()
    for tables in (table[None], draws):
        np.testing.assert_allclose(tables.sum(2), np.repeat(rows[None], len(tables), 0), atol=1e-4)
        np.testing.assert_allclose(tables.sum(1), np.repeat(cols[None], len(tables), 0), atol=1e-4)
    told = sum(s.counts for s in surveys)  # what the polls say as they stand
    assert _misplaced(table, truth) < 0.6 * _misplaced(told / told.sum(), truth)
    assert _misplaced(table, truth) < 3
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    assert ((truth > low - 1e-3) & (truth < high + 1e-3)).mean() > 0.8
    with pytest.raises(ValueError, match="no surveys"):
        pp.fit([], earlier, later, town, traits)


def test_chains_that_disagree_are_refused():
    chains = np.random.default_rng(1).dirichlet(np.ones(9) * 50, (4, 200)).reshape(4, 200, 3, 3)
    assert pp.agreed(chains).shape == (800, 3, 3)
    chains[0, :, 0, 0] *= 1.3
    with pytest.raises(RuntimeError, match="chains disagree"):
        pp.agreed(chains)


def test_what_people_say_keeps_the_later_vote():
    truth = _truth(2)
    rows = truth.sum(1)
    said = np.array(pp._reported(jnp.array(truth), 0.3, 0.4, 0.7, rows))
    np.testing.assert_allclose(said.sum(0), truth.sum(0), atol=1e-12)  # only the earlier vote is misremembered
    assert (np.diag(said)[:-1] > np.diag(truth)[:-1]).all() and (said[-1, :-1] < truth[-1, :-1]).all()
    np.testing.assert_allclose(pp._reported(jnp.array(truth), 0.0, 0.0, 0.7, rows), truth, atol=1e-12)
    forgot = np.array(pp._reported(jnp.array(truth), 0.3, 0.0, 0.7, rows))
    np.testing.assert_allclose(forgot, recall(jnp.array(truth), 0.3, K - 1), atol=1e-12)


def test_the_bounds_hold_the_truth_and_the_traits_are_on_one_scale():
    earlier, later, _, traits, truth = _places()
    least, most = pp.bounds(earlier, later)
    assert (least <= truth + 1e-12).all() and (truth <= most + 1e-12).all() and (least <= most).all()
    z = pp.components(np.c_[traits, np.full(len(traits), 7.0), 2 * traits[:, 0] + 1])
    assert z.shape[1] == 5 - 1  # a trait that never changes says nothing
    np.testing.assert_allclose(z[:, :3].std(0), 1)


def test_a_past_pair_on_official_totals_and_its_figures(monkeypatch):
    rng = np.random.default_rng(8)
    codes = [f"{d:02d}{t:02d}{i:02d}" for d in (1, 2) for t in (1, 2) for i in range(5)]
    earlier = 3000 * rng.dirichlet(ROWS * 25, len(codes)) + 1
    links = _truth(4) / _truth(4).sum(1, keepdims=True)
    later = earlier @ links
    results = {1: pd.DataFrame(1.01 * earlier, codes), 2: pd.DataFrame(1.02 * later, codes)}
    monkeypatch.setattr(pairs, "parish_results", lambda year, mainland: results[year])
    monkeypatch.setattr(pairs, "parish_pair", lambda first, second: (np.array(codes), earlier, later))
    monkeypatch.setattr(pairs, "parish_traits", lambda codes: np.zeros((len(codes), 2)))
    asked = {}

    def fit(surveys, earlier, later, town, traits, district):
        asked.update(town=town, district=district)
        table = fit_totals(links, earlier.sum(0), later.sum(0)) / earlier.sum()
        return table, fit_totals(links * np.exp(rng.normal(0, 0.2, (90, K, K))), *_many(table, 90))

    monkeypatch.setattr(pairs, "fit", fit)
    monkeypatch.setattr(pairs, "PLACE_DRAWS", 60)
    table, draws, roll = pairs.fit_pair([], 1, 2)
    assert asked["town"].max() == 3 and asked["district"].max() == 1
    assert roll == pytest.approx(1.01 * earlier.sum())
    for m, axis in ((earlier, 2), (later, 1)):
        np.testing.assert_allclose(draws.sum(axis), np.repeat((m.sum(0) / m.sum())[None], 90, 0), atol=1e-6)

    kept = pairs.again(table, draws)
    ad = table[0, :-1] / table[0, :-1].sum()
    assert kept["AD"]["PS"][0] == pytest.approx(100 * ad[1], abs=0.06)  # the table's figure, not the draws' mean
    assert all(low <= middle <= high for row in kept.values() for middle, low, high in row.values())
    for flows in [pairs.net(table, draws, roll), *pairs.by_municipio(table, draws, 1, 2).values()]:
        assert len(flows) == 6 and all(
            low <= middle <= high and middle >= 0 for middle, low, high in map(_votes, flows)
        )
    assert set(pairs.by_municipio(table, draws, 1, 2)) == {"0101", "0102", "0201", "0202"}


def _many(table, n):
    return np.repeat(table.sum(1)[None], n, 0), np.repeat(table.sum(0)[None], n, 0)


def _votes(flow):
    return flow["votes"]


def test_every_mainland_parish_has_census_traits():
    codes, _, _ = parish_pair(2024, 2025)
    traits = pairs.parish_traits(codes)
    assert traits.shape[0] == len(codes) and np.isfinite(traits).all()


def test_the_night_reads_the_projection_and_refuses_a_broken_one(tmp_path, capsys):
    lists = list(CATEGORIES[:8]) + ["OTH", "BN", "ABS"]
    votes = np.random.default_rng(1).dirichlet(np.r_[COLS[:8], COLS[8] / 2, COLS[8] / 2, COLS[9]] * 400, (2, 40)) * 1e6
    file, links, out = tmp_path / "votes.npz", tmp_path / "links.json", tmp_path / "night.json"
    np.savez(file, votes=votes, lists=np.array(lists), counted=np.array([0.2, 0.6]))
    links.write_text(json.dumps({"pair": [2024, 2025], "categories": CATEGORIES, "table": _truth().tolist()}))
    draws, counted = read_projection(str(file))
    assert counted == 0.6
    np.testing.assert_allclose(draws[:, 8], votes[1, :, 8] + votes[1, :, 9])
    assert night_main(["--links", str(links), "--projection", str(file), "--out", str(out)]) == 0
    made = json.loads(out.read_text())
    assert made["run"]["previous"] == 2025 and made["run"]["counted"] == 0.6
    for row in made["to"].values():
        assert sum(v[0] for v in row.values()) == pytest.approx(100, abs=1)
    np.savez(file, votes=votes[..., :10], lists=np.array(lists[:10]), counted=np.array([0.2, 0.6]))
    assert night_main(["--links", str(links), "--projection", str(file), "--out", str(out)]) == 2
    assert "TRANSFERS REFUSED" in capsys.readouterr().err


def test_official_results_add_up():
    for year in (2022, 2024, 2025):
        assert (parish_results(year).to_numpy() >= 0).all()
        assert sum(national_result(year).values()) == pytest.approx(1)
    codes, a, b = parish_pair(2024, 2025)
    assert len(codes) > 2800
    np.testing.assert_allclose(a.sum(1), b.sum(1))


def _csv(tmp_path, rows):
    path = tmp_path / "tables.csv"
    path.write_text("\n".join([",".join(COLUMNS)] + [",".join(map(str, r)) for r in rows]) + "\n", encoding="utf-8")
    return str(path)


def _table(name, house="A", start="2026-05-28", end="2026-06-01", keep=80.0, size=150):
    rows = []
    for g in PARTIES:
        other = "PS" if g != "PS" else "AD"
        rows += [
            (name, house, start, end, g, size, g, keep),
            (name, house, start, end, g, size, other, 90 - keep),
            (name, house, start, end, g, size, "UND", 10),
        ]
    return rows


def test_tables_are_read_and_refused(tmp_path):
    (table,) = read_tables(_csv(tmp_path, _table("t1")))
    assert table.middle == "2026-05-30" and table.people["AD"] == 150
    assert table.survey.counts.shape == (len(PARTIES), K - 1)
    ad = table.survey.counts[0]
    assert ad[0] / ad.sum() == pytest.approx(80 / 90)
    assert table.survey.counts.sum() == pytest.approx(8 * 150 / 1.5 * 0.9)
    for bad, reason in (
        ([("t", "A", "2026-05-28", "2026-06-01", "XX", 90, "AD", 100)], "unknown names XX"),
        ([("t", "A", "2026-05-28", "2026-06-01", "AD", 90, "AD", 70)], "add up to 100"),
        ([("t", "A", "May", "June", "AD", 90, "AD", 100)], "isoformat"),
        ([("t", "A", "2026-06-01", "2026-05-28", "AD", 90, "AD", 100)], "ends before it starts"),
        ([("t", "A", "2026-05-28", "2026-06-01", "AD", "", "AD", 100)], "no size for AD"),
        ([("t", "A", "2026-05-28", "2026-06-01", "AD", 90, "AD", 50)] * 2, "there twice"),
        ([], "no tables"),
    ):
        with pytest.raises(ValueError, match=reason):
            read_tables(_csv(tmp_path, bad))


def _nowcast():
    shares = dict(zip(PARTIES, (0.28, 0.27, 0.26, 0.07, 0.05, 0.03, 0.025, 0.015)))
    before = {p: v for p, v in national_result(2025).items() if p in PARTIES}
    before = {p: v / sum(before.values()) for p, v in before.items()}
    trend = {"dates": ["2025-05-18", "2026-12-01"], "parties": {p: {"mean": [before[p], shares[p]]} for p in PARTIES}}
    run = {"id": "TEST", "as_of": "2026-12-02", "last_poll": "2026-12-01"}
    nowcast = {
        "run": run,
        "previous": {"date": "2025-05-18"},
        "trend": trend,
        "national": [{"party": p, "mean": v} for p, v in shares.items()],
    }
    draws = np.random.default_rng(0).dirichlet(np.array(list(shares.values())) * 1500, 400)
    return nowcast, [{"original_sample_id": i, "vote": dict(zip(PARTIES, map(float, d)))} for i, d in enumerate(draws)]


def test_what_the_website_reads(tmp_path):
    nowcast, seats = _nowcast()
    rows = (
        _table("t1")
        + _table("t2", "B", "2026-07-28", "2026-08-01", 75)
        + _table("t3", "A", "2026-10-28", "2026-11-01", 70)
    )
    rows = [r[:5] + (30,) + r[6:] if r[4] == "PAN" else r for r in rows]  # 90 people in the three polls
    tables = read_tables(_csv(tmp_path, rows))
    out = nc.build(nowcast, seats, tables)
    json.dumps(out)
    assert out["kind"] == "vote-transfers" and out["run"]["previous"] == "2025-05-18"
    asked = set(PARTIES) - {"PAN"}  # nobody was asked who had not voted, and too few who had voted PAN
    assert set(out["to"]) == set(out["people"]) == set(out["if_nobody_forgot"]) == asked
    assert set(out["from"]) == set(CATEGORIES[:-1])
    assert out["surveys"][0] == {"house": "A", "fieldwork_start": "2026-05-28", "fieldwork_end": "2026-06-01"}
    for group in out["to"].values():
        assert sum(v[0] for v in group.values()) == pytest.approx(100, abs=0.5)
        assert all(lo <= hi and 0 <= mid <= 100 for mid, lo, hi in group.values())
    assert all(r["points"][0] >= nc.NET_FLOOR for r in out["net"])
    assert {r["from"] for r in out["net"]} <= set(PARTIES)
    assert OTHER not in out["parties"] and "forget" not in out["run"]  # not a figure to publish about a house


def test_refuses_what_must_not_be_published(tmp_path):
    nowcast, seats = _nowcast()
    tables = read_tables(_csv(tmp_path, _table("t1")))
    with pytest.raises(nc.TransfersRefused, match="at least 3"):
        nc.build(nowcast, seats, tables)
    with pytest.raises(nc.TransfersRefused, match="no national vote"):
        nc.national_draws([{"original_sample_id": 0}])
    good = np.zeros((5, K, K))
    good[:, :9, :9] = 1 / 81
    with pytest.raises(nc.TransfersRefused, match="points away"):
        nc.check(good, nowcast)
    with pytest.raises(nc.TransfersRefused, match="add up to one"):
        nc.check(2 * good, nowcast)
