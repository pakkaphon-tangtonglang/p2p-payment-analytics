import hashlib
from pathlib import Path

import pandas as pd
import pytest

from p2p.ingest.run import ingest
from p2p.ingest.xes import file_md5, parse_xes, read_events, write_events
from p2p.schemas import EVENTS

# Two traces, same layout as the real log. Trace attributes are written AFTER the first
# event in trace 2 on purpose: XES does not promise attributes come first.
SMALL_XES = """<?xml version="1.0" encoding="UTF-8"?>
<log xes.version="1849.2016">
  <global scope="trace">
    <string key="concept:name" value="UNKNOWN"/>
    <string key="Vendor" value="UNKNOWN"/>
  </global>
  <global scope="event">
    <string key="concept:name" value="UNKNOWN"/>
    <date key="time:timestamp" value="1970-01-01T00:00:00.000Z"/>
  </global>
  <trace>
    <string key="concept:name" value="2000000000_00001"/>
    <string key="Purchasing Document" value="2000000000"/>
    <string key="Item Type" value="Standard"/>
    <string key="Item Category" value="3-way match, invoice before GR"/>
    <string key="Vendor" value="vendorID_0000"/>
    <string key="Document Type" value="EC Purchase order"/>
    <string key="Spend area text" value="CAPEX &amp; SOCS"/>
    <string key="Company" value="companyID_0000"/>
    <event>
      <string key="org:resource" value="user_000"/>
      <string key="concept:name" value="Create Purchase Order Item"/>
      <float key="Cumulative net worth (EUR)" value="298.0"/>
      <date key="time:timestamp" value="2018-01-02T13:53:00.000Z"/>
    </event>
    <event>
      <string key="org:resource" value="user_000"/>
      <string key="concept:name" value="Record Goods Receipt"/>
      <float key="Cumulative net worth (EUR)" value="298.0"/>
      <date key="time:timestamp" value="2018-01-02T13:53:00.000Z"/>
    </event>
  </trace>
  <trace>
    <event>
      <string key="concept:name" value="Create Purchase Order Item"/>
      <date key="time:timestamp" value="2018-02-01T10:00:00.000+01:00"/>
    </event>
    <string key="concept:name" value="2000000001_00010"/>
    <string key="Purchasing Document" value="2000000001"/>
    <string key="Item Type" value="Service"/>
    <string key="Item Category" value="3-way match, invoice after GR"/>
    <string key="Vendor" value="vendorID_0001"/>
    <string key="Document Type" value="Standard PO"/>
    <string key="Company" value="companyID_0000"/>
  </trace>
</log>
"""


@pytest.fixture
def small_xes(tmp_path: Path) -> Path:
    path = tmp_path / "small.xes"
    path.write_text(SMALL_XES, encoding="utf-8")
    return path


def test_parsed_events_match_the_schema(small_xes: Path) -> None:
    EVENTS.validate(parse_xes(small_xes))


def test_one_row_per_event_and_globals_are_not_events(small_xes: Path) -> None:
    events = parse_xes(small_xes)
    assert len(events) == 3
    assert "UNKNOWN" not in set(events["case_id"]) | set(events["activity"])


def test_trace_attributes_are_copied_to_every_event(small_xes: Path) -> None:
    events = parse_xes(small_xes)
    first = events[events["case_id"] == "2000000000_00001"]
    assert set(first["vendor"]) == {"vendorID_0000"}
    assert set(first["spend_area"]) == {"CAPEX & SOCS"}  # XML entity decoded


def test_attributes_after_events_still_reach_those_events(small_xes: Path) -> None:
    second = parse_xes(small_xes).iloc[2]
    assert second["case_id"] == "2000000001_00010"
    assert second["item_type"] == "Service"
    assert second["purchasing_document"] == "2000000001"


def test_event_seq_is_file_order_across_the_whole_log(small_xes: Path) -> None:
    assert parse_xes(small_xes)["event_seq"].tolist() == [0, 1, 2]


def test_equal_timestamps_keep_file_order(small_xes: Path) -> None:
    events = parse_xes(small_xes)
    tied = events[events["case_id"] == "2000000000_00001"].sort_values(["timestamp", "event_seq"])
    assert tied["activity"].tolist() == ["Create Purchase Order Item", "Record Goods Receipt"]


def test_timestamps_are_converted_to_utc(small_xes: Path) -> None:
    ts = parse_xes(small_xes)["timestamp"]
    assert str(ts.dt.tz) == "UTC"
    assert ts.iloc[2] == pd.Timestamp("2018-02-01T09:00:00Z")


def test_missing_optional_attributes_become_null(small_xes: Path) -> None:
    second = parse_xes(small_xes).iloc[2]
    assert second["resource"] is None
    assert pd.isna(second["net_worth_eur"])
    assert second["spend_area"] is None


def test_parquet_round_trip_keeps_values_and_types(small_xes: Path, tmp_path: Path) -> None:
    events = parse_xes(small_xes)
    out = tmp_path / "events.parquet"
    write_events(events, out)
    back = read_events(out)
    pd.testing.assert_frame_equal(back, events)
    EVENTS.validate(back)


def test_file_md5_matches_hashlib(small_xes: Path) -> None:
    assert file_md5(small_xes) == hashlib.md5(small_xes.read_bytes()).hexdigest()


def test_ingest_refuses_a_file_with_the_wrong_md5(small_xes: Path, tmp_path: Path) -> None:
    out = tmp_path / "events.parquet"
    with pytest.raises(ValueError, match="MD5"):
        ingest(small_xes, out, expected_md5="0" * 32)
    assert not out.exists()


def test_ingest_refuses_a_partial_log(small_xes: Path, tmp_path: Path) -> None:
    out = tmp_path / "events.parquet"
    with pytest.raises(ValueError, match="251,734"):
        ingest(small_xes, out, expected_md5=file_md5(small_xes))
    assert not out.exists()
