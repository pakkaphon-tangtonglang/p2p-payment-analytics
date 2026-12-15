"""Run sql/08_throughput.sql: Aalen-Johansen cycle time, waits between steps, payment weekdays."""

import duckdb
import pandas as pd

from p2p.transform.quality import SQL_DIR

THROUGHPUT_SQL = SQL_DIR / "08_throughput.sql"
THROUGHPUT_TABLES = ("throughput_summary", "throughput_km", "transition_waits", "payment_weekdays")
# a step pair must occur in at least this many cases to rank in the report (a median over a
# handful of cases is noise); the marts keep every pair
MIN_CASES_PER_TRANSITION = 100


def build_throughput(con: duckdb.DuckDBPyConnection) -> None:
    """Build the THROUGHPUT_TABLES (needs core_events and cases from sql/02_cases.sql)."""
    con.execute(THROUGHPUT_SQL.read_text(encoding="utf-8"))


def read_throughput_tables(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    return {name: con.sql(f"SELECT * FROM {name}").df() for name in THROUGHPUT_TABLES}


def slowest_transitions(waits: pd.DataFrame, category: str, by: str, top: int) -> pd.DataFrame:
    """The `top` step pairs of `category` by `by` (median_wait_days or total_wait_days)."""
    rows = waits.loc[
        (waits["item_category"] == category) & (waits["n_cases"] >= MIN_CASES_PER_TRANSITION)
    ]
    return rows.sort_values(by, ascending=False).head(top).reset_index(drop=True)
