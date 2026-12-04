"""Run sql/01_quality.sql and stop when a data fact that a decision relies on has changed."""

from pathlib import Path

import duckdb
import pandas as pd

SQL_DIR = Path(__file__).resolve().parents[3] / "sql"
QUALITY_SQL = SQL_DIR / "01_quality.sql"

# Facts measured on the full log (MD5-checked). Each one backs a decision: if it stops being
# true, the decision must be revisited before any number is reported.
# Facts not listed here (vendor_creates_outside_window, events_before_create, same_time_repeats)
# are reported but not enforced.
QUALITY_EXPECTATIONS: dict[str, str] = {
    "n_cases": "251734",
    "n_events": "1595923",
    "cases_without_exactly_one_create": "0",  # every duration starts at the one Create (D-B1)
    "core_events_before_create": "0",  # no negative durations (D-B9 2.1)
    "create_ts_min": "2018-01-01T02:42:00Z",  # D-B6: keep every PO
    "create_ts_max": "2019-01-17T14:32:00Z",
    "log_end": "2019-01-18T13:34:00Z",  # D-B6: censor date
    "consignment_cases_with_ir_or_ci": "0",  # D-B2
    "two_way_cases_with_gr": "0",  # D-B5
    "cases: 3-way match, invoice before GR": "221010",
    "cases: 3-way match, invoice after GR": "15182",
    "cases: 2-way match": "1044",
    "cases: Consignment": "14498",
}


def run_quality(con: duckdb.DuckDBPyConnection, events: pd.DataFrame) -> dict[str, str]:
    """Register `events` as raw_events, build table quality_checks, return it as {name: value}."""
    con.register("raw_events", events)
    con.execute(QUALITY_SQL.read_text(encoding="utf-8"))
    rows: list[tuple[str, str]] = con.sql(
        "SELECT check_name, fact_value FROM quality_checks"
    ).fetchall()
    return dict(rows)


def check_quality(facts: dict[str, str]) -> None:
    """Raise listing every expected fact that is missing or different."""
    problems = [
        f"{name}: expected {expected}, got {facts.get(name, '<missing>')}"
        for name, expected in QUALITY_EXPECTATIONS.items()
        if facts.get(name) != expected
    ]
    if problems:
        msg = "data facts changed, revisit the decisions before going on:\n" + "\n".join(problems)
        raise ValueError(msg)
