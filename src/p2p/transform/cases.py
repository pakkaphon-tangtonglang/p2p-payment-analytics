"""Run sql/02-05: one row per case: outcome, compliance, "slower than typical" labels, DA flags."""

import duckdb
import numpy as np
import pandas as pd

from p2p.transform.quality import SQL_DIR

CASES_SQL = SQL_DIR / "02_cases.sql"
COMPLIANCE_SQL = SQL_DIR / "03_compliance.sql"
SLOW_LABELS_SQL = SQL_DIR / "04_slow_labels.sql"
FLAGS_SQL = SQL_DIR / "05_case_flags.sql"

# Train/test cutoff T (D-B4 rev. 1.1, D-B9 3.7)
SPLIT_CUTOFF = pd.Timestamp("2018-10-11T00:00:00Z")

THRESHOLD_COLUMNS = ["item_category", "p75_days", "p90_days"]


def build_cases(
    con: duckdb.DuckDBPyConnection,
    events: pd.DataFrame,
    split_cutoff: pd.Timestamp,
    observed_until: pd.Timestamp | None = None,
) -> None:
    """Register `events` as raw_events and build tables core_events, cases, case_compliance.

    `observed_until` = None: censor at the log's own end (D-B6). Use `build_cases_as_of` for a
    view as of an earlier moment.
    """
    con.register("raw_events", events)
    con.execute(
        """
        CREATE OR REPLACE TABLE run_params AS
        SELECT ?::TIMESTAMPTZ AS split_cutoff, ?::TIMESTAMPTZ AS observed_until
        """,
        [
            split_cutoff.to_pydatetime(),
            None if observed_until is None else observed_until.to_pydatetime(),
        ],
    )
    con.execute(CASES_SQL.read_text(encoding="utf-8"))
    con.execute(COMPLIANCE_SQL.read_text(encoding="utf-8"))
    con.execute(FLAGS_SQL.read_text(encoding="utf-8"))


def build_cases_as_of(
    con: duckdb.DuckDBPyConnection, events: pd.DataFrame, cutoff: pd.Timestamp
) -> None:
    """The case tables as they looked at `cutoff` (glossary "วันตัด T": train = censor at T).

    Keeps only items created before `cutoff` and only events before it, then censors at
    `cutoff`: a payment, delete or reactivate after it is unknown in this view.
    """
    is_create = events["activity"] == "Create Purchase Order Item"
    first_create = events.loc[is_create].groupby("case_id")["timestamp"].min()
    created_before = first_create.index[first_create < cutoff]
    known = events.loc[events["case_id"].isin(created_before) & (events["timestamp"] < cutoff)]
    build_cases(con, known.reset_index(drop=True), cutoff, observed_until=cutoff)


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
            case_slow.urgent_p90,
            case_flags.paid_while_deleted,
            case_flags.stale_180
        FROM cases
        INNER JOIN case_compliance ON cases.case_id = case_compliance.case_id
        INNER JOIN case_slow ON cases.case_id = case_slow.case_id
        INNER JOIN case_flags ON cases.case_id = case_flags.case_id
        ORDER BY cases.case_id
    """
    return con.sql(query).df().rename(columns={"in_l1": "in_L1", "in_l2": "in_L2"})
