"""The vote-transfer tables: totals exact, truths recovered, and wrong inputs refused.

Every figure here is invented. The surveys' tables come from unpublished breakdowns and never enter
this repository."""

import json

import numpy as np
import pandas as pd
import pytest

from src.vote_transfers import CATEGORIES, OTHER, PARTIES
from src.vote_transfers import nowcast as nc
from src.vote_transfers import pairs, parish_model
from src.vote_transfers.model import Survey, TransferModel, recall
from src.vote_transfers.night import fit_totals
from src.vote_transfers.night import main as night_main
from src.vote_transfers.night import night_draws, read_projection
from src.vote_transfers.pairs import with_parishes
from src.vote_transfers.parish_model import census_of, halfway, parish_table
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


def test_parishes_mend_a_survey_that_leans_and_keep_every_total():
    rng = np.random.default_rng(3)
    truth = _truth(4)
    town = np.repeat(np.arange(12), 15)
    links = (truth / truth.sum(1, keepdims=True)) * np.exp(rng.normal(0, 0.2, (12, K, K)))[town]
    earlier = 3000 * rng.dirichlet(ROWS * 25, len(town)) + 1
    tables = links / links.sum(2, keepdims=True) * earlier[:, :, None]
    true, later = tables.sum(0) / tables.sum(), tables.sum(1)
    leaning = true * np.exp(rng.normal(0, 0.4, (K, K)))
    leaning = fit_totals(leaning, earlier.sum(0), later.sum(0)) / earlier.sum()
    moved = with_parishes(leaning, town, earlier, later)
    assert _misplaced(moved, true) < 0.8 * _misplaced(leaning, true)
    np.testing.assert_allclose(moved.sum(1), earlier.sum(0) / earlier.sum(), atol=1e-6)
    np.testing.assert_allclose(moved.sum(0), later.sum(0) / earlier.sum(), atol=1e-6)


def _country():
    """An invented country: how loyal a place is follows its one census figure, and the polls lean."""
    rng = np.random.default_rng(8)
    truth = _truth(4)
    town, census = np.repeat(np.arange(8), 10), rng.normal(0, 1, (80, 1))
    links = np.log(truth / truth.sum(1, keepdims=True)) + 0.3 * census[:, :, None] * np.eye(K)
    links = np.exp(links + rng.normal(0, 0.15, (8, K, K))[town])
    earlier = 3000 * rng.dirichlet(ROWS * 25, len(town)) + 1
    tables = links / links.sum(2, keepdims=True) * earlier[:, :, None]
    true, later = tables.sum(0) / tables.sum(), tables.sum(1)
    leaning = true * np.exp(rng.normal(0, 0.25, K))[:, None] * np.exp(rng.normal(0, 0.25, K))
    return true, town, earlier, later, census, _surveys(leaning / leaning.sum(), 0.3, n=2000)


def test_one_fit_of_polls_and_parishes_keeps_every_total_and_mends_the_polls():
    true, town, earlier, later, census, surveys = _country()
    together = parish_table(surveys, town, earlier, later, census, K - 1)
    np.testing.assert_allclose(together.sum(1), earlier.sum(0) / earlier.sum(), atol=1e-4)
    np.testing.assert_allclose(together.sum(0), later.sum(0) / earlier.sum(), atol=1e-4)
    printed = sum(s.counts for s in surveys)
    assert _misplaced(together, true) < 0.7 * _misplaced(printed / printed.sum(), true)


def test_the_one_fit_listens_to_the_polls_the_parishes_and_the_census(monkeypatch):
    _, town, earlier, later, census, surveys = _country()
    fit = lambda s=surveys, z=census: parish_table(s, town, earlier, later, z, K - 1)
    together = fit()
    silent = [Survey(s.name, s.house, 0 * s.counts, s.groups, s.answers) for s in surveys]
    assert _misplaced(fit(s=silent), together) > 1
    assert _misplaced(fit(z=0 * census), together) > 0.02
    for name in ("PLACES_COUNT", "SD_UNSEEN"):
        with monkeypatch.context() as without:
            without.setattr(parish_model, name, 0.0)
            assert _misplaced(fit(), together) > 0.02, name


def test_a_past_pair_is_halfway_and_its_draws_follow_the_table(monkeypatch):
    _, town, earlier, later, census, surveys = _country()
    codes = [f"{t:04d}{i:02d}" for i, t in enumerate(town)]
    results = {1: pd.DataFrame(earlier, codes), 2: pd.DataFrame(later, codes)}
    monkeypatch.setattr(pairs, "parish_results", lambda year, mainland: results[year])
    monkeypatch.setattr(pairs, "parish_pair", lambda first, second: (codes, earlier, later))
    monkeypatch.setattr(pairs, "census_of", lambda asked: census)
    monkeypatch.setattr(pairs, "DRAWS", 60)
    table, draws, roll = pairs.fit_pair(surveys, 1, 2)
    rows, cols = earlier.sum(0) / roll, later.sum(0) / roll

    alone = TransferModel(surveys, earlier.sum(0), later.sum(0), K - 1).fit().table
    settled = with_parishes(alone, town, earlier, later)
    together = parish_table(surveys, town, earlier, later, census, K - 1)
    np.testing.assert_allclose(table, halfway(settled, together, rows, cols), atol=1e-6)
    np.testing.assert_allclose(table, halfway(together, settled, rows, cols), atol=1e-6)
    np.testing.assert_allclose(halfway(settled, settled, rows, cols), settled, atol=1e-6)
    np.testing.assert_allclose(draws.sum(2), np.repeat(rows[None], len(draws), 0), atol=1e-4)
    # The draws moved with the table: from `settled`, in the same direction and about as far.
    moved, middle = np.log(table / settled), np.log(draws).mean(0) - np.log(settled)
    assert 0.7 < (table * moved * middle).sum() / (table * moved**2).sum() < 1.3


def test_every_parish_of_the_past_pairs_has_its_census_figures():
    for first, second in ((2022, 2024), (2024, 2025)):
        codes = parish_pair(first, second)[0]
        census = census_of(codes)
        assert census.shape == (len(codes), 8) and np.isfinite(census).all()
        np.testing.assert_allclose(census.mean(0), 0, atol=1e-3)  # standardised over the parishes
        np.testing.assert_allclose(census.std(0), 1, atol=1e-3)
    with pytest.raises(ValueError, match="no census figures for 1 parishes, such as 999999"):
        census_of([codes[0], "999999"])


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
