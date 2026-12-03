"""Data contracts checked at runtime (pandera). Types say "a DataFrame"; these say which one.

Lowest layer: every other module may import it, it imports nothing from p2p.
"""

import pandas as pd
import pandera.pandas as pa

ITEM_CATEGORIES = (
    "3-way match, invoice before GR",
    "3-way match, invoice after GR",
    "2-way match",
    "Consignment",
)

ITEM_TYPES = ("Standard", "Consignment", "Service", "Third-party", "Subcontracting", "Limit")

# Published counts for the full BPI Challenge 2019 log (PLAN.md, 4TU dataset page).
RAW_CASE_COUNT = 251_734
RAW_EVENT_COUNT = 1_595_923


def _one_item_category_per_case(df: pd.DataFrame) -> bool:
    per_case: pd.Series[int] = df.groupby("case_id")["item_category"].nunique()
    return bool(per_case.le(1).all())


def _case_attributes_constant(df: pd.DataFrame) -> bool:
    per_case = df.groupby("case_id")[["purchasing_document", "item_type"]].nunique()
    return bool(per_case.le(1).all().all())


def _event_seq_unique(df: pd.DataFrame) -> bool:
    return bool(df["event_seq"].is_unique)


def _po_matches_case_id(df: pd.DataFrame) -> bool:
    """case_id is '<PO>_<item>': a mismatch means the parser mixed up trace attributes."""
    prefix = df["case_id"].str.split("_", n=1).str[0]
    return bool(prefix.eq(df["purchasing_document"]).all())


# One row per event, one column per XES attribute we keep. Produced by p2p.ingest.
EVENTS = pa.DataFrameSchema(
    {
        "case_id": pa.Column(str, nullable=False),  # XES trace concept:name, e.g. 2000000000_00001
        "activity": pa.Column(str, nullable=False),  # event concept:name
        # position in the XES file: breaks ties between equal timestamps
        "event_seq": pa.Column(int, pa.Check.ge(0), nullable=False),
        "timestamp": pa.Column(pd.DatetimeTZDtype(tz="UTC"), nullable=False),
        "resource": pa.Column(str, nullable=True),  # org:resource
        "net_worth_eur": pa.Column(float, nullable=True),  # linearly scaled: relative use only
        "item_category": pa.Column(str, pa.Check.isin(ITEM_CATEGORIES), nullable=False),
        "vendor": pa.Column(str, nullable=False),
        "document_type": pa.Column(str, nullable=False),
        "spend_area": pa.Column(str, nullable=True),
        "company": pa.Column(str, nullable=False),
        "purchasing_document": pa.Column(str, nullable=False),  # PO number: one PO = one split
        "item_type": pa.Column(str, pa.Check.isin(ITEM_TYPES), nullable=False),
    },
    checks=[
        pa.Check(_one_item_category_per_case, name="one_item_category_per_case"),
        pa.Check(_case_attributes_constant, name="case_attributes_constant"),
        pa.Check(_event_seq_unique, name="event_seq_unique"),
        pa.Check(_po_matches_case_id, name="po_matches_case_id"),
    ],
    strict=True,
    coerce=False,
)


def check_full_log_counts(events: pd.DataFrame) -> None:
    """The unfiltered log must match the published size exactly (catches truncated parses)."""
    cases = events["case_id"].nunique()
    if cases != RAW_CASE_COUNT or len(events) != RAW_EVENT_COUNT:
        msg = (
            f"expected {RAW_CASE_COUNT:,} cases / {RAW_EVENT_COUNT:,} events, "
            f"got {cases:,} / {len(events):,}"
        )
        raise ValueError(msg)
