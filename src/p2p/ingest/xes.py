"""Stream the BPI Challenge 2019 XES log into one events table (schema: p2p.schemas.EVENTS).

The file is ~729 MB, so it is read with iterparse and each trace is freed once its rows are
stored. Trace attributes are copied onto every event of the trace. `event_seq` is the
event's position in the file: it is the tie-breaker when two events share a timestamp.
"""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

# XES attribute key -> events column. Trace level: same value for every event in the trace.
TRACE_KEYS = {
    "concept:name": "case_id",
    "Purchasing Document": "purchasing_document",
    "Item Type": "item_type",
    "Item Category": "item_category",
    "Vendor": "vendor",
    "Document Type": "document_type",
    "Spend area text": "spend_area",
    "Company": "company",
}
EVENT_KEYS = {
    "concept:name": "activity",
    "time:timestamp": "timestamp",
    "org:resource": "resource",
    "Cumulative net worth (EUR)": "net_worth_eur",
}
ATTRIBUTE_TAGS = {"string", "date", "float", "int", "boolean", "id"}


def file_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_xes(path: Path) -> pd.DataFrame:
    """One row per event, in file order. Missing attributes become null (schema decides)."""
    event_cols: dict[str, list[str | None]] = {col: [] for col in EVENT_KEYS.values()}
    trace_cols: dict[str, list[str | None]] = {col: [] for col in TRACE_KEYS.values()}

    in_global = in_trace = in_event = False
    trace_attrs: dict[str, str] = {}
    event_attrs: dict[str, str] = {}
    trace_start = 0
    root: ET.Element | None = None

    for kind, elem in ET.iterparse(path, events=("start", "end")):
        tag = elem.tag
        if kind == "start":
            if root is None:
                root = elem
            elif tag == "global":
                in_global = True
            elif tag == "trace":
                in_trace, trace_attrs, trace_start = True, {}, len(event_cols["activity"])
            elif tag == "event":
                in_event, event_attrs = True, {}
            continue

        if tag in ATTRIBUTE_TAGS and not in_global:
            key, value = elem.get("key"), elem.get("value")
            if key is not None and value is not None:
                if in_event:
                    event_attrs[key] = value
                elif in_trace:
                    trace_attrs[key] = value
        elif tag == "global":
            in_global = False
        elif tag == "event":
            for key, col in EVENT_KEYS.items():
                event_cols[col].append(event_attrs.get(key))
            in_event = False
        elif tag == "trace":
            n_events = len(event_cols["activity"]) - trace_start
            for key, col in TRACE_KEYS.items():
                trace_cols[col].extend([trace_attrs.get(key)] * n_events)
            in_trace = False
            if root is not None:
                root.clear()  # free the finished trace: keeps memory flat on the full log

    n = len(event_cols["activity"])
    return pd.DataFrame(
        {
            "case_id": trace_cols["case_id"],
            "activity": event_cols["activity"],
            "event_seq": pd.Series(range(n), dtype="int64"),
            "timestamp": pd.to_datetime(
                pd.Series(event_cols["timestamp"], dtype=object), utc=True, format="ISO8601"
            ),
            "resource": event_cols["resource"],
            "net_worth_eur": pd.to_numeric(pd.Series(event_cols["net_worth_eur"], dtype=object)),
            "item_category": trace_cols["item_category"],
            "vendor": trace_cols["vendor"],
            "document_type": trace_cols["document_type"],
            "spend_area": trace_cols["spend_area"],
            "company": trace_cols["company"],
            "purchasing_document": trace_cols["purchasing_document"],
            "item_type": trace_cols["item_type"],
        }
    )


def write_events(events: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(path, index=False, engine="pyarrow")


def read_events(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path, engine="pyarrow")
