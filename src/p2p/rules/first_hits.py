"""When does each worklist rule first fire for an item? (input of the alarm cost model, D7)

The worklist is read once a day: a snapshot "today = as_of" at every UTC midnight, each built
from events before that midnight only (build_worklist). An item's first hit for a rule = the
first snapshot that lists it. p2p.ml cannot import this layer (import contract), so the result
goes through data/processed/marts/rule_first_hits.parquet.

Run from the project root after the ingest step (about 10 minutes):
    python -m p2p.rules.first_hits
"""

import logging
from pathlib import Path

import duckdb
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.rules.worklist import RULE_COLUMNS, build_worklist
from p2p.transform.cases import THRESHOLD_COLUMNS
from p2p.transform.run import EVENTS_PARQUET

# The alarm backtests start at fold 2's cutoff (decision log C1): items created before it are
# never scored, so their snapshots are skipped.
CREATED_FROM = pd.Timestamp("2018-05-19T00:00:00Z")
THRESHOLDS_PARQUET = Path("data/processed/marts/slow_thresholds.parquet")
FIRST_HITS_PARQUET = Path("data/processed/marts/rule_first_hits.parquet")
CREATE = "Create Purchase Order Item"
FIRST_HIT_COLUMNS = ["case_id", "rule", "first_hit_ts", "created_from"]

log = logging.getLogger(__name__)


def items_created_from(events: pd.DataFrame, created_from: pd.Timestamp) -> pd.DataFrame:
    """All events of the items whose first Create is at or after `created_from`."""
    first = events.loc[events["activity"] == CREATE].groupby("case_id")["timestamp"].min()
    keep = first.index[first >= created_from]
    return events.loc[events["case_id"].isin(keep)].reset_index(drop=True)


def snapshot_days(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """Every UTC midnight after `start` up to the first midnight after `end`."""
    first = start.floor("D") + pd.Timedelta(days=1)
    last = end.floor("D") + pd.Timedelta(days=1)
    return list(pd.date_range(first, last, freq="D"))


def first_rule_hits(
    events: pd.DataFrame,
    created_from: pd.Timestamp,
    thresholds: pd.DataFrame,
    days: list[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """case_id, rule, first_hit_ts for items created from `created_from` (daily snapshots).

    `days` defaults to every midnight from `created_from` to the last event.
    """
    subset = items_created_from(events, created_from)
    if days is None:
        # "Vendor creates" carries the document date, which runs past the log (B6)
        system = ~subset["activity"].str.startswith("Vendor creates")
        days = snapshot_days(created_from, subset.loc[system, "timestamp"].max())
    hits: list[pd.DataFrame] = []
    seen: set[tuple[str, str]] = set()
    with duckdb.connect() as con:
        for as_of in days:
            worklist = build_worklist(con, subset, as_of, thresholds)
            long = worklist.melt(
                id_vars="case_id", value_vars=RULE_COLUMNS, var_name="rule", value_name="hit"
            )
            new = long.loc[long["hit"].astype(bool), ["case_id", "rule"]]
            keys = list(zip(new["case_id"], new["rule"], strict=True))
            fresh = [key not in seen for key in keys]
            seen.update(keys)
            hits.append(new.loc[fresh].assign(first_hit_ts=as_of))
    out = pd.concat(hits, ignore_index=True) if hits else pd.DataFrame(columns=["case_id", "rule"])
    out["created_from"] = created_from
    return (
        out.reindex(columns=FIRST_HIT_COLUMNS)
        .sort_values(["case_id", "rule"])
        .reset_index(drop=True)
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    # rule d needs a P90; a and b do not. Same shape as p2p.ml.thresholds.choose_thresholds.
    saved = pd.read_parquet(THRESHOLDS_PARQUET)
    thresholds = saved.loc[saved["p75_days"].notna(), THRESHOLD_COLUMNS].reset_index(drop=True)
    hits = first_rule_hits(events, CREATED_FROM, thresholds)
    FIRST_HITS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    hits.to_parquet(FIRST_HITS_PARQUET, index=False)
    log.info("wrote %s: %s", FIRST_HITS_PARQUET, hits["rule"].value_counts().to_dict())


if __name__ == "__main__":
    main()
