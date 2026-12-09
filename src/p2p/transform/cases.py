"""Run sql/02-04: one row per case with outcome, compliance and the "slower than typical" labels."""

import duckdb
import numpy as np
import pandas as pd

from p2p.transform.quality import SQL_DIR

CASES_SQL = SQL_DIR / "02_cases.sql"
COMPLIANCE_SQL = SQL_DIR / "03_compliance.sql"
SLOW_LABELS_SQL = SQL_DIR / "04_slow_labels.sql"

# Train/test cutoff T (D-B4 rev. 1.1, D-B9 3.7)
SPLIT_CUTOFF = pd.Timestamp("2018-10-11T00:00:00Z")

THRESHOLD_COLUMNS = ["item_category", "p75_days", "p90_days"]


def build_cases(
    con: duckdb.DuckDBPyConnection, events: pd.DataFrame, split_cutoff: pd.Timestamp
) -> None:
    """Register `events` as raw_events and build tables core_events, cases, case_compliance."""
    con.register("raw_events", events)
    con.execute(
        "CREATE OR REPLACE TABLE run_params AS SELECT ?::TIMESTAMPTZ AS split_cutoff",
        [split_cutoff.to_pydatetime()],
    )
    con.execute(CASES_SQL.read_text(encoding="utf-8"))
    con.execute(COMPLIANCE_SQL.read_text(encoding="utf-8"))


def build_slow_labels(con: duckdb.DuckDBPyConnection, thresholds: pd.DataFrame) -> None:
    """Build table case_slow from P75/P90 in days per item category (NaN = not reached, D-B4).

    Thresholds are learned with Kaplan-Meier on the training period (later step); a category
    missing from `thresholds` gets no label.
    """
    if list(thresholds.columns) != THRESHOLD_COLUMNS:
        msg = f"thresholds must have columns {THRESHOLD_COLUMNS}, got {list(thresholds.columns)}"
        raise ValueError(msg)
    values = thresholds[["p75_days", "p90_days"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        msg = "thresholds must be finite: leave a category out when KM never reaches it (D-B4)"
        raise ValueError(msg)
    con.register("thresholds_input", thresholds)
    con.execute(
        """
        CREATE OR REPLACE TABLE thresholds AS
        SELECT
            item_category::VARCHAR AS item_category,
            p75_days::DOUBLE AS p75_days,
            p90_days::DOUBLE AS p90_days
        FROM thresholds_input
        """
    )
    con.execute(SLOW_LABELS_SQL.read_text(encoding="utf-8"))


def read_case_table(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """cases + case_compliance + case_slow, one row per case (build_slow_labels must run first)."""
    query = """
        SELECT
            cases.*,
            case_compliance.compliant,
            case_compliance.compliant_ckm,
            case_compliance.ci_without_ir,
            case_compliance.cancel_without_target,
            case_slow.slow_p75,
            case_slow.urgent_p90
        FROM cases
        INNER JOIN case_compliance ON cases.case_id = case_compliance.case_id
        INNER JOIN case_slow ON cases.case_id = case_slow.case_id
        ORDER BY cases.case_id
    """
    return con.sql(query).df().rename(columns={"in_l1": "in_L1", "in_l2": "in_L2"})
