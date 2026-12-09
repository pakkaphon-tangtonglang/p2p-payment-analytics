"""sql/01_quality.sql: one row per data fact, nothing filtered (D-B6)."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from p2p.transform.quality import QUALITY_EXPECTATIONS, check_quality, run_quality

FIXTURES = Path(__file__).parent / "fixtures"


def _golden_events() -> pd.DataFrame:
    events = pd.read_csv(FIXTURES / "golden_events.csv", dtype=str)
    events["event_seq"] = events["event_seq"].astype(int)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    return events


def _event(case_id: str, activity: str, ts: str, category: str, seq: int) -> dict[str, object]:
    return {
        "case_id": case_id,
        "activity": activity,
        "event_seq": seq,
        "timestamp": pd.Timestamp(ts, tz="UTC"),
        "item_category": category,
    }


def _facts(events: pd.DataFrame) -> dict[str, str]:
    con = duckdb.connect()
    return run_quality(con, events)


def test_golden_fixture_facts() -> None:
    facts = _facts(_golden_events())
    assert facts["n_cases"] == "34"
    assert facts["n_events"] == "158"
    assert facts["cases_without_exactly_one_create"] == "0"
    assert facts["create_ts_min"] == "2018-01-08T10:00:00Z"
    assert facts["create_ts_max"] == "2018-12-01T12:00:00Z"
    # C10's Remove Payment Block sits exactly on log end; its 2020 "Vendor creates" is ignored
    assert facts["log_end"] == "2019-01-18T13:34:00Z"
    assert facts["vendor_creates_outside_window"] == "2"  # C06 (1948) and C10 (2020)
    assert facts["events_before_create"] == "0"
    assert facts["core_events_before_create"] == "0"
    assert facts["same_time_repeats"] == "0"
    assert facts["consignment_cases_with_ir_or_ci"] == "0"
    assert facts["two_way_cases_with_gr"] == "0"
    assert facts["cases: 3-way match, invoice before GR"] == "21"
    assert facts["cases: 3-way match, invoice after GR"] == "8"
    assert facts["cases: 2-way match"] == "2"
    assert facts["cases: Consignment"] == "3"


def test_each_problem_is_counted() -> None:
    before, cons, two = "3-way match, invoice before GR", "Consignment", "2-way match"
    rows = [
        # X1: two Creates; a requisition (normal) and a GR (impossible) before the first Create
        _event("X1", "Create Purchase Requisition Item", "2018-02-28T00:00:00Z", before, 0),
        _event("X1", "Record Goods Receipt", "2018-03-01T00:00:00Z", before, 1),
        _event("X1", "Create Purchase Order Item", "2018-03-02T00:00:00Z", before, 2),
        _event("X1", "Create Purchase Order Item", "2018-03-03T00:00:00Z", before, 3),
        # X2: no Create at all, and the same activity twice at the same time
        _event("X2", "Record Invoice Receipt", "2018-04-01T00:00:00Z", before, 4),
        _event("X2", "Record Invoice Receipt", "2018-04-01T00:00:00Z", before, 5),
        # X3: consignment with an invoice (D-B2 says this never happens)
        _event("X3", "Create Purchase Order Item", "2018-05-01T00:00:00Z", cons, 6),
        _event("X3", "Record Invoice Receipt", "2018-05-02T00:00:00Z", cons, 7),
        # X4: 2-way with a goods receipt
        _event("X4", "Create Purchase Order Item", "2018-06-01T00:00:00Z", two, 8),
        _event("X4", "Record Goods Receipt", "2018-06-02T00:00:00Z", two, 9),
    ]
    facts = _facts(pd.DataFrame(rows))
    assert facts["cases_without_exactly_one_create"] == "2"  # X1 (two), X2 (none)
    assert facts["events_before_create"] == "2"
    assert facts["core_events_before_create"] == "1"  # only the GR would give a negative duration
    assert facts["same_time_repeats"] == "1"
    assert facts["consignment_cases_with_ir_or_ci"] == "1"
    assert facts["two_way_cases_with_gr"] == "1"


def test_check_quality_passes_when_facts_match() -> None:
    facts = dict(QUALITY_EXPECTATIONS)
    check_quality(facts)


def test_check_quality_names_every_mismatch() -> None:
    facts = dict(QUALITY_EXPECTATIONS)
    facts["n_cases"] = "1"
    facts["two_way_cases_with_gr"] = "5"
    with pytest.raises(ValueError, match="n_cases") as err:
        check_quality(facts)
    assert "two_way_cases_with_gr" in str(err.value)


def test_check_quality_fails_when_a_fact_is_missing() -> None:
    facts = dict(QUALITY_EXPECTATIONS)
    del facts["log_end"]
    with pytest.raises(ValueError, match="log_end"):
        check_quality(facts)
