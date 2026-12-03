"""Raw XES -> data/processed/events.parquet, refusing to write anything that fails a check.

Run from the project root:  python -m p2p.ingest.run
"""

import logging
import time
from pathlib import Path

from p2p.ingest.xes import file_md5, parse_xes, write_events
from p2p.schemas import EVENTS, check_full_log_counts

RAW_XES = Path("data/raw/BPI_Challenge_2019.xes")
EVENTS_PARQUET = Path("data/processed/events.parquet")
# https://data.4tu.nl/articles/dataset/BPI_Challenge_2019/12715853
RAW_MD5 = "4eb909242351193a61e1c15b9c3cc814"

log = logging.getLogger(__name__)


def ingest(raw: Path, out: Path, expected_md5: str) -> None:
    """Every check runs before the write, so a bad parse never leaves a parquet behind."""
    started = time.perf_counter()

    actual_md5 = file_md5(raw)
    if actual_md5 != expected_md5:
        msg = f"MD5 of {raw} is {actual_md5}, expected {expected_md5}: re-download the log"
        raise ValueError(msg)
    log.info("MD5 ok (%s)", actual_md5)

    events = parse_xes(raw)
    log.info("parsed %s events in %.0f s", f"{len(events):,}", time.perf_counter() - started)

    check_full_log_counts(events)
    EVENTS.validate(events, lazy=True)
    log.info("schema ok: %s cases", f"{events['case_id'].nunique():,}")

    write_events(events, out)
    log.info("wrote %s (%.0f s total)", out, time.perf_counter() - started)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest(RAW_XES, EVENTS_PARQUET, RAW_MD5)


if __name__ == "__main__":
    main()
