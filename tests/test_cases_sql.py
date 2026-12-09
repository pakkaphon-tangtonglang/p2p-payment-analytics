"""sql/02-04 against the golden fixture: every expected cell must match (tests/fixtures)."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from p2p.transform.cases import build_cases, build_slow_labels, read_case_table

FIXTURES = Path(__file__).parent / "fixtures"

# tests/fixtures/golden_params.md (invented for the fixture, not real data values)
GOLDEN_SPLIT_CUTOFF = pd.Timestamp("2018-10-11T00:00:00Z")
GOLDEN_THRESHOLDS = pd.DataFrame(
    {
        "item_category": [
            "3-way match, invoice before GR",
            "3-way match, invoice after GR",
        ],
        "p75_days": [60.0, 70.0],
        "p90_days": [100.0, 180.0],  # after-GR: P90 not reached -> 180-day fallback (D-B4)
    }
)

BOOL_COLUMNS = [
    "in_payment_model",
    "deleted_for_real",
    "is_complete",
    "compliant",
    "compliant_ckm",
    "ci_without_ir",
    "cancel_without_target",
    "in_L1",
    "in_L2",
    "slow_p75",
    "urgent_p90",
    "paid_while_deleted",
    "stale_180",
]
NUMBER_COLUMNS = [
    "first_payment_days",
    "event_observed",
    "duration_days",
    "n_cycles",
    "l1_days",
    "l2_days",
    "consignment_gr_days",
    "consignment_event_observed",
    "consignment_duration_days",
]


def _golden_events() -> pd.DataFrame:
    events = pd.read_csv(FIXTURES / "golden_events.csv", dtype=str)
    events["event_seq"] = events["event_seq"].astype(int)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    return events


def _build(events: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    build_cases(con, events, GOLDEN_SPLIT_CUTOFF)
    build_slow_labels(con, GOLDEN_THRESHOLDS)
    return read_case_table(con).set_index("case_id").sort_index()


def _as_bool(values: pd.Series) -> pd.Series:
    """Expected booleans are 'True'/'False'/'' (NaN); compare as object with None for NaN."""
    mapping = {"True": True, "False": False, "true": True, "false": False}
    return values.map(lambda v: mapping.get(str(v)) if pd.notna(v) else None)


@pytest.fixture(scope="module")
def actual() -> pd.DataFrame:
    return _build(_golden_events())


@pytest.fixture(scope="module")
def expected() -> pd.DataFrame:
    return (
        pd.read_csv(FIXTURES / "golden_expected.csv", dtype=str).set_index("case_id").sort_index()
    )


def test_one_row_per_case(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    assert list(actual.index) == list(expected.index)


@pytest.mark.parametrize("column", BOOL_COLUMNS)
def test_boolean_column_matches_fixture(
    actual: pd.DataFrame, expected: pd.DataFrame, column: str
) -> None:
    got = _as_bool(actual[column].astype(object))
    want = _as_bool(expected[column])
    mismatches = {case: (want[case], got[case]) for case in want.index if want[case] != got[case]}
    assert mismatches == {}, f"{column}: case -> (expected, got)"


@pytest.mark.parametrize("column", NUMBER_COLUMNS)
def test_number_column_matches_fixture(
    actual: pd.DataFrame, expected: pd.DataFrame, column: str
) -> None:
    got = pd.to_numeric(actual[column], errors="raise").astype(float)
    want = pd.to_numeric(expected[column], errors="raise").astype(float)
    close = np.isclose(got, want, atol=5e-5, equal_nan=True)
    mismatches = {case: (want[case], got[case]) for case in want.index[~close]}
    assert mismatches == {}, f"{column}: case -> (expected, got)"


def test_item_category_and_split_match_fixture(
    actual: pd.DataFrame, expected: pd.DataFrame
) -> None:
    assert actual["item_category"].tolist() == expected["item_category"].tolist()
    assert actual["split"].tolist() == expected["split"].tolist()


def _event(case_id: str, activity: str, day: int, seq: int) -> dict[str, object]:
    return {
        "case_id": case_id,
        "activity": activity,
        "event_seq": seq,
        "timestamp": pd.Timestamp("2018-03-01T00:00:00Z") + pd.Timedelta(days=day),
        "item_category": "Consignment",
        "purchasing_document": case_id.split("_")[0],
    }


def test_cancel_removes_the_most_recent_active_record() -> None:
    """D-B9 2.3 on nested cancels: GR1, GR2, cancel (-> GR2), cancel (-> GR1), GR3."""
    rows = [
        _event("9000000001_00001", "Create Purchase Order Item", 0, 1),
        _event("9000000001_00001", "Record Goods Receipt", 1, 2),
        _event("9000000001_00001", "Record Goods Receipt", 2, 3),
        _event("9000000001_00001", "Cancel Goods Receipt", 3, 4),
        _event("9000000001_00001", "Cancel Goods Receipt", 4, 5),
        _event("9000000001_00001", "Record Goods Receipt", 9, 6),
    ]
    cases = _build(pd.DataFrame(rows))
    assert cases.loc["9000000001_00001", "consignment_gr_days"] == pytest.approx(9.0)
    assert not cases.loc["9000000001_00001", "cancel_without_target"]


def test_orphan_cancel_does_not_cancel_a_later_record() -> None:
    """Cancel before any GR is ignored (and flagged); the GR after it stays active."""
    rows = [
        _event("9000000002_00001", "Create Purchase Order Item", 0, 1),
        _event("9000000002_00001", "Cancel Goods Receipt", 1, 2),
        _event("9000000002_00001", "Record Goods Receipt", 4, 3),
        _event("9000000002_00001", "Record Goods Receipt", 6, 4),
        _event("9000000002_00001", "Cancel Goods Receipt", 7, 5),
    ]
    cases = _build(pd.DataFrame(rows))
    assert cases.loc["9000000002_00001", "consignment_gr_days"] == pytest.approx(4.0)
    assert cases.loc["9000000002_00001", "cancel_without_target"]


def _before_gr_event(activity: str, day: float, seq: int) -> dict[str, object]:
    return {
        "case_id": "9000000003_00001",
        "activity": activity,
        "event_seq": seq,
        "timestamp": pd.Timestamp("2018-03-01T00:00:00Z") + pd.Timedelta(days=day),
        "item_category": "3-way match, invoice before GR",
        "purchasing_document": "9000000003",
    }


def test_ci_in_the_same_minute_as_the_first_gr_means_not_in_l1() -> None:
    """D-B9 2.6/2.7: a CI at the landmark time counts as paid (0 real cases, so not in fixture)."""
    rows = [
        _before_gr_event("Create Purchase Order Item", 0, 1),
        _before_gr_event("Record Invoice Receipt", 3, 2),
        _before_gr_event("Clear Invoice", 5, 3),
        _before_gr_event("Record Goods Receipt", 5, 4),
    ]
    cases = _build(pd.DataFrame(rows))
    assert not cases.loc["9000000003_00001", "in_L1"]
    assert pd.isna(cases.loc["9000000003_00001", "l1_days"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_thresholds_must_be_finite(bad: float) -> None:
    """Guardrail 6b: an unreachable percentile is left out of the table, never NaN/inf."""
    thresholds = GOLDEN_THRESHOLDS.copy()
    thresholds.loc[0, "p90_days"] = bad
    con = duckdb.connect()
    build_cases(con, _golden_events(), GOLDEN_SPLIT_CUTOFF)
    with pytest.raises(ValueError, match="finite"):
        build_slow_labels(con, thresholds)


def test_no_thresholds_gives_no_labels() -> None:
    con = duckdb.connect()
    build_cases(con, _golden_events(), GOLDEN_SPLIT_CUTOFF)
    build_slow_labels(con, pd.DataFrame(columns=["item_category", "p75_days", "p90_days"]))
    table = read_case_table(con)
    assert table["slow_p75"].isna().all()
    assert table["urgent_p90"].isna().all()
