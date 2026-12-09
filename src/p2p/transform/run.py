"""events.parquet -> data/processed/p2p.duckdb + marts/cases.parquet, stopping on any failed check.

Run from the project root:  python -m p2p.transform.run
"""

import logging
from pathlib import Path

import duckdb
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.transform.cases import SPLIT_CUTOFF, build_cases, build_slow_labels, read_case_table
from p2p.transform.quality import QUALITY_EXPECTATIONS, check_quality, run_quality

EVENTS_PARQUET = Path("data/processed/events.parquet")
DUCKDB_FILE = Path("data/processed/p2p.duckdb")
CASES_PARQUET = Path("data/processed/marts/cases.parquet")

# P75/P90 come from Kaplan-Meier on the training period (later step); until then no labels.
NO_THRESHOLDS = pd.DataFrame(columns=["item_category", "p75_days", "p90_days"])

log = logging.getLogger(__name__)


def check_case_table(cases: pd.DataFrame, n_cases: int) -> None:
    """One row per case, none lost or duplicated (guardrail 4)."""
    if len(cases) != n_cases or not cases["case_id"].is_unique:
        msg = f"cases table has {len(cases):,} rows for {n_cases:,} cases (or duplicate case_id)"
        raise ValueError(msg)


def transform(events_path: Path, db_path: Path, cases_path: Path) -> None:
    events = read_events(events_path)
    with duckdb.connect(db_path) as con:
        facts = run_quality(con, events)
        for name, value in facts.items():
            tag = "checked" if name in QUALITY_EXPECTATIONS else "info"
            log.info("%-40s %-22s (%s)", name, value, tag)
        check_quality(facts)
        log.info("quality ok: %d facts match", len(QUALITY_EXPECTATIONS))

        build_cases(con, events, SPLIT_CUTOFF)
        build_slow_labels(con, NO_THRESHOLDS)
        cases = read_case_table(con)

    check_case_table(cases, int(facts["n_cases"]))
    cases_path.parent.mkdir(parents=True, exist_ok=True)
    cases.to_parquet(cases_path, index=False)
    log.info("wrote %s (%s rows)", cases_path, f"{len(cases):,}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    transform(EVENTS_PARQUET, DUCKDB_FILE, CASES_PARQUET)


if __name__ == "__main__":
    main()
