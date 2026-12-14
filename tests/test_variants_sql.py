"""Variants (sql/07, decision log B12): path per case, frequency ranking, 80% coverage."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from p2p.transform.cases import SPLIT_CUTOFF, build_cases
from p2p.transform.variants import build_variants, read_variant_tables

FIXTURES = Path(__file__).parent / "fixtures"
A, B = "cat A", "cat B"


def _build(
    events: list[tuple[str, int, str]], cases: list[tuple[str, str, bool]]
) -> duckdb.DuckDBPyConnection:
    """Minimal core_events (case_id, ord, activity) and cases (case_id, category, complete)."""
    con = duckdb.connect()
    con.register("ev", pd.DataFrame(events, columns=["case_id", "ord", "activity"]))
    con.register("cs", pd.DataFrame(cases, columns=["case_id", "item_category", "is_complete"]))
    con.execute("CREATE TABLE core_events AS SELECT * FROM ev")
    con.execute("CREATE TABLE cases AS SELECT * FROM cs")
    build_variants(con)
    return con


def _path(case_id: str, *activities: str) -> list[tuple[str, int, str]]:
    return [(case_id, k + 1, activity) for k, activity in enumerate(activities)]


@pytest.fixture
def toy() -> duckdb.DuckDBPyConnection:
    # cat A: x>y twice, y>x once (same activities, other order = other variant), x>x once
    events = [
        *_path("c1", "x", "y"),
        *_path("c2", "x", "y"),
        *_path("c3", "y", "x"),
        *_path("c4", "x", "x"),
        *_path("c5", "x", "y"),
    ]
    cases = [("c1", A, True), ("c2", A, False), ("c3", A, True), ("c4", A, True), ("c5", B, True)]
    return _build(events, cases)


def test_variant_is_the_ordered_path_with_repeats(toy: duckdb.DuckDBPyConnection) -> None:
    paths = dict(toy.sql("SELECT case_id, variant FROM case_variants").fetchall())
    assert paths == {"c1": "x > y", "c2": "x > y", "c3": "y > x", "c4": "x > x", "c5": "x > y"}


def test_counts_rank_by_frequency_then_text(toy: duckdb.DuckDBPyConnection) -> None:
    counts, _ = read_variant_tables(toy)
    counts = counts.loc[counts["definition"] == "exact"]
    cat_a = counts.loc[counts["item_category"] == A]
    assert cat_a["variant"].tolist() == ["x > y", "x > x", "y > x"]
    assert cat_a["n_cases"].tolist() == [2, 1, 1]
    assert cat_a["n_complete"].tolist() == [1, 1, 1]
    assert cat_a["cum_share"].tolist() == pytest.approx([0.5, 0.75, 1.0])
    whole = counts.loc[counts["item_category"] == "All"]
    assert whole["n_cases"].sum() == 5
    assert whole.iloc[0]["variant"] == "x > y"
    assert whole.iloc[0]["n_cases"] == 3


def test_coverage_counts_exactly_80_percent(toy: duckdb.DuckDBPyConnection) -> None:
    _, coverage = read_variant_tables(toy)
    row = coverage.loc[coverage["definition"] == "exact"].set_index("item_category")
    # cat A: 50%, 75%, 100% -> 3 variants; All (5 cases): 3/5 = 60%, 4/5 = 80% exactly -> 2
    assert row.loc[A, "variants_for_80pct"] == 3
    assert row.loc["All", "variants_for_80pct"] == 2
    assert row.loc[A, "n_variants"] == 3
    assert row.loc[A, "singleton_variants"] == 2


def test_golden_log_gives_one_variant_row_per_case() -> None:
    events = pd.read_csv(FIXTURES / "golden_events.csv", dtype=str)
    events["event_seq"] = events["event_seq"].astype(int)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    with duckdb.connect() as con:
        build_cases(con, events, SPLIT_CUTOFF)
        build_variants(con)
        n_cases = con.execute("SELECT COUNT(*) FROM cases").fetchone()
        rows = con.execute("SELECT COUNT(*), COUNT(DISTINCT case_id) FROM case_variants").fetchone()
        n_core = con.execute("SELECT COUNT(*) FROM core_events").fetchone()
        n_steps = con.execute(
            "SELECT SUM(LEN(STRING_SPLIT(variant, ' > '))) FROM case_variants"
        ).fetchone()
        total = con.execute(
            "SELECT SUM(n_cases) FROM variant_counts"
            " WHERE item_category = 'All' AND definition = 'exact'"
        ).fetchone()
    assert n_cases is not None and rows is not None and n_core is not None
    assert rows == (n_cases[0], n_cases[0])
    assert n_steps is not None and n_steps[0] == n_core[0]  # no event lost or added
    assert total is not None and total[0] == n_cases[0]


def test_collapsed_counts_only_adjacent_repeats_once() -> None:
    events = [
        *_path("c1", "create", "gr", "ses", "ses", "ses", "ir", "gr"),
        *_path("c2", "create", "gr", "ses", "ir", "gr"),
    ]
    con = _build(events, [("c1", A, True), ("c2", A, True)])
    paths = dict(con.sql("SELECT case_id, variant_collapsed FROM case_variants").fetchall())
    # the run of 3 SES becomes one; the second GR is not adjacent to the first, so it stays
    assert paths["c1"] == "create > gr > ses > ir > gr"
    assert paths["c1"] == paths["c2"]
    counts, coverage = read_variant_tables(con)
    exact = coverage.set_index(["definition", "item_category"])
    assert exact.loc[("exact", A), "n_variants"] == 2
    assert exact.loc[("collapsed", A), "n_variants"] == 1
    assert counts.loc[counts["definition"] == "collapsed", "n_cases"].iloc[0] == 2
