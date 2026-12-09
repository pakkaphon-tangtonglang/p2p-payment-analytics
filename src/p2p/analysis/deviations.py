"""Deviation table and rework (sql/09, sql/10) on the full log, slow labels from the train P75."""

import duckdb
import pandas as pd

from p2p.analysis.throughput import build_throughput
from p2p.transform.cases import (
    SPLIT_CUTOFF,
    THRESHOLD_COLUMNS,
    build_cases,
    build_cases_as_of,
    build_slow_labels,
)
from p2p.transform.quality import SQL_DIR

DEVIATIONS_SQL = SQL_DIR / "09_deviations.sql"
REWORK_SQL = SQL_DIR / "10_rework.sql"
DA_TABLES = (
    "case_attributes",
    "deviation_summary",
    "case_rework",
    "rework_by_dimension",
    "rework_pareto",
)
# D-B4 rev. 1.3: no P75 -> no labels for the category; no P90 -> 180 days (same rule as
# p2p.ml.thresholds.choose_thresholds, which this layer may not import; a test keeps them equal)
URGENT_FALLBACK_DAYS = 180.0


def train_thresholds(events: pd.DataFrame) -> pd.DataFrame:
    """P75/P90 per category from Kaplan-Meier on the view as of T (B4: learned on train, locked)."""
    with duckdb.connect() as con:
        build_cases_as_of(con, events, SPLIT_CUTOFF)
        build_throughput(con)
        # throughput_km also holds consignment (time to GR): payment-model categories only
        km = con.sql(
            """
            SELECT
                item_category,
                MIN(t_days) FILTER (WHERE survival <= 0.25 + 1e-9) AS p75_days,
                MIN(t_days) FILTER (WHERE survival <= 0.10 + 1e-9) AS p90_days
            FROM throughput_km
            WHERE item_category IN (SELECT item_category FROM cases WHERE in_payment_model)
            GROUP BY item_category
            ORDER BY item_category
            """
        ).df()
    km = km.loc[km["p75_days"].notna()].copy()
    km["p90_days"] = km["p90_days"].fillna(URGENT_FALLBACK_DAYS)
    return km[THRESHOLD_COLUMNS].reset_index(drop=True)


def build_da_tables(
    con: duckdb.DuckDBPyConnection, events: pd.DataFrame, thresholds: pd.DataFrame
) -> None:
    """Full-log case tables, then DA_TABLES (also leaves cases/core_events for other SQL)."""
    build_cases(con, events, SPLIT_CUTOFF)
    build_slow_labels(con, thresholds)
    con.execute(DEVIATIONS_SQL.read_text(encoding="utf-8"))
    con.execute(REWORK_SQL.read_text(encoding="utf-8"))


def read_da_tables(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    return {name: con.sql(f"SELECT * FROM {name}").df() for name in DA_TABLES}
