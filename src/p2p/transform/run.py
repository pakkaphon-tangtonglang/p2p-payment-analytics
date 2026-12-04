"""events.parquet -> data/processed/p2p.duckdb (quality_checks), stopping if a data fact changed.

Run from the project root:  python -m p2p.transform.run
"""

import logging
from pathlib import Path

import duckdb

from p2p.ingest.xes import read_events
from p2p.transform.quality import QUALITY_EXPECTATIONS, check_quality, run_quality

EVENTS_PARQUET = Path("data/processed/events.parquet")
DUCKDB_FILE = Path("data/processed/p2p.duckdb")

log = logging.getLogger(__name__)


def transform(events_path: Path, db_path: Path) -> None:
    events = read_events(events_path)
    with duckdb.connect(db_path) as con:
        facts = run_quality(con, events)
    for name, value in facts.items():
        tag = "checked" if name in QUALITY_EXPECTATIONS else "info"
        log.info("%-40s %-22s (%s)", name, value, tag)
    check_quality(facts)
    log.info("quality ok: %d facts match", len(QUALITY_EXPECTATIONS))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    transform(EVENTS_PARQUET, DUCKDB_FILE)


if __name__ == "__main__":
    main()
