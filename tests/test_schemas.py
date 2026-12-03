import pandas as pd
import pandera.errors as pa_errors
import pytest

from p2p.schemas import EVENTS, check_full_log_counts

SCHEMA_ERRORS = (pa_errors.SchemaError, pa_errors.SchemaErrors)


def _events(**overrides: list[object]) -> pd.DataFrame:
    data: dict[str, list[object]] = {
        "case_id": ["2000000000_00001", "2000000000_00001"],
        "activity": ["Create Purchase Order Item", "Record Goods Receipt"],
        "event_seq": [0, 1],
        "timestamp": pd.to_datetime(["2018-01-02T13:53:00Z", "2018-03-06T06:44:00Z"]).tolist(),
        "resource": ["user_000", "user_000"],
        "net_worth_eur": [298.0, 298.0],
        "item_category": ["3-way match, invoice before GR"] * 2,
        "vendor": ["vendorID_0000"] * 2,
        "document_type": ["EC Purchase order"] * 2,
        "spend_area": ["CAPEX & SOCS"] * 2,
        "company": ["companyID_0000"] * 2,
        "purchasing_document": ["2000000000"] * 2,
        "item_type": ["Standard"] * 2,
    }
    data.update(overrides)
    df = pd.DataFrame(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def test_valid_events_pass() -> None:
    EVENTS.validate(_events())


@pytest.mark.parametrize(
    ("column", "bad_values"),
    [
        ("item_category", ["3-way match, invoice before GR", "Some new category"]),
        ("case_id", [None, "2000000000_00001"]),
        ("timestamp", [None, pd.Timestamp("2018-03-06T06:44:00Z")]),
        ("item_type", [None, "Standard"]),
        ("item_type", ["Standard", "Unknown type"]),
        ("purchasing_document", [None, "2000000000"]),
    ],
)
def test_invalid_column_is_rejected(column: str, bad_values: list[object]) -> None:
    with pytest.raises(SCHEMA_ERRORS):
        EVENTS.validate(_events(**{column: bad_values}))


def test_case_with_two_categories_is_rejected() -> None:
    mixed = _events(item_category=["3-way match, invoice before GR", "2-way match"])
    with pytest.raises(SCHEMA_ERRORS):
        EVENTS.validate(mixed)


def test_unexpected_column_is_rejected() -> None:
    extra = _events().assign(leaked_label=[1, 0])
    with pytest.raises(SCHEMA_ERRORS):
        EVENTS.validate(extra)


def test_partial_log_fails_count_check() -> None:
    with pytest.raises(ValueError, match="251,734"):
        check_full_log_counts(_events())


def test_duplicate_event_seq_is_rejected() -> None:
    with pytest.raises(SCHEMA_ERRORS):
        EVENTS.validate(_events(event_seq=[0, 0]))


def test_negative_event_seq_is_rejected() -> None:
    with pytest.raises(SCHEMA_ERRORS):
        EVENTS.validate(_events(event_seq=[-1, 0]))


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("item_type", ["Standard", "Service"]),
        ("purchasing_document", ["2000000000", "2000000001"]),
    ],
)
def test_case_attribute_must_be_constant(column: str, values: list[object]) -> None:
    with pytest.raises(SCHEMA_ERRORS):
        EVENTS.validate(_events(**{column: values}))


def test_po_must_match_case_id_prefix() -> None:
    with pytest.raises(SCHEMA_ERRORS):
        EVENTS.validate(_events(purchasing_document=["2000000001"] * 2))
