"""Learn P75/P90 on the training view, then add the "slower than typical" labels to the cases mart.

Run from the project root after the transform step (it reads the tables in p2p.duckdb):
    python -m p2p.transform.run
    python -m p2p.ml.slow_labels_run
"""

import logging
from pathlib import Path

import duckdb
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml.thresholds import learn_thresholds
from p2p.transform.cases import SPLIT_CUTOFF, build_slow_labels, read_case_table
from p2p.transform.run import CASES_PARQUET, DUCKDB_FILE, EVENTS_PARQUET, check_case_table

THRESHOLDS_PARQUET = Path("data/processed/marts/slow_thresholds.parquet")

log = logging.getLogger(__name__)


def label_cases(events_path: Path, db_path: Path, cases_path: Path, thresholds_path: Path) -> None:
    if not db_path.exists():
        msg = f"{db_path} not found: run `python -m p2p.transform.run` first"
        raise FileNotFoundError(msg)
    events = read_events(events_path)

    thresholds, km = learn_thresholds(events, SPLIT_CUTOFF)
    report = km.merge(thresholds, on="item_category", how="left")
    report.insert(0, "learned_before", SPLIT_CUTOFF)
    for row in report.itertuples(index=False):
        log.info("%s", row)

    with duckdb.connect(db_path) as con:
        build_slow_labels(con, thresholds)
        cases = read_case_table(con)

    check_case_table(cases, events["case_id"].nunique())
    thresholds_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_parquet(thresholds_path, index=False)
    cases.to_parquet(cases_path, index=False)
    log.info("wrote %s and %s (%s rows)", thresholds_path, cases_path, f"{len(cases):,}")
    shares = cases.groupby("item_category")[["slow_p75", "urgent_p90"]].mean()
    log.info("share labelled (of items with a label):\n%s", pd.DataFrame(shares).round(3))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    label_cases(EVENTS_PARQUET, DUCKDB_FILE, CASES_PARQUET, THRESHOLDS_PARQUET)


if __name__ == "__main__":
    main()
