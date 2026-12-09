"""Run sql/07_variants.sql: path per case (exact and collapsed, B12), frequencies, 80% coverage."""

import duckdb
import pandas as pd

from p2p.transform.quality import SQL_DIR

VARIANTS_SQL = SQL_DIR / "07_variants.sql"
COVERAGE_SHARE = 0.8  # PLAN DA 1; the SQL compares cum_cases * 10 >= n_cases * 8


def build_variants(con: duckdb.DuckDBPyConnection) -> None:
    """Build case_variants, variant_counts, variant_coverage (needs core_events and cases)."""
    con.execute(VARIANTS_SQL.read_text(encoding="utf-8"))


def read_variant_tables(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(variant_counts, variant_coverage) as DataFrames."""
    counts = con.sql(
        "SELECT * FROM variant_counts ORDER BY definition, item_category, variant_rank"
    ).df()
    coverage = con.sql("SELECT * FROM variant_coverage ORDER BY definition, item_category").df()
    return counts, coverage
