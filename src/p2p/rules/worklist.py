"""Deterministic worklist rules a, b, d for a snapshot "today = as_of" (decision log D1).

Each hit names an action and an owner. Rule c (IR value vs PO value) was dropped (D1).
"""

import duckdb
import pandas as pd

from p2p.transform.cases import build_cases_as_of, build_slow_labels
from p2p.transform.quality import SQL_DIR

WORKLIST_SQL = SQL_DIR / "06_worklist_rules.sql"

RULE_COLUMNS = ["rule_a", "rule_b", "rule_d"]

# D-D1: action and owner per rule (shown next to each hit in the worklist)
RULE_ACTIONS = {
    "rule_a": ("Invoice received, no goods receipt > 7 days: check receipt", "purchasing"),
    "rule_b": ("Payment block not removed > 7 days after goods receipt: release", "AP"),
    "rule_d": ("Open past the category P90: chase", "AP"),
}


def build_worklist(
    con: duckdb.DuckDBPyConnection,
    events: pd.DataFrame,
    as_of: pd.Timestamp,
    thresholds: pd.DataFrame,
) -> pd.DataFrame:
    """case_id + rule_a/rule_b/rule_d for every item created before `as_of`.

    Uses only events before `as_of` (the as-of view), so a later event cannot change a hit.
    `thresholds` = the locked P75/P90 table (p2p.ml.thresholds), same as build_slow_labels.
    """
    build_cases_as_of(con, events, as_of)
    build_slow_labels(con, thresholds)
    con.execute(WORKLIST_SQL.read_text(encoding="utf-8"))
    return con.sql("SELECT * FROM worklist ORDER BY case_id").df()
