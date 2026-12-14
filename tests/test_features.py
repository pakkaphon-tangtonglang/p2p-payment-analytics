"""Landmark features (decision log C3, C5): only allowlisted columns, no event after the landmark,
no forbidden activity, and hand-computed values for each feature."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from p2p.ml import features as ft

FIXTURES = Path(__file__).parent / "fixtures"
PRIOR = 2.0  # any fixed GR-lag prior: the tests compare runs that share it


def _with_attributes(events: pd.DataFrame) -> pd.DataFrame:
    """Golden events carry no L0 attributes: add constant ones."""
    return events.assign(
        document_type="Standard PO",
        spend_area="Sales",
        company="companyID_0000",
        net_worth_eur=100.0,
    )


def _golden_events() -> pd.DataFrame:
    events = pd.read_csv(FIXTURES / "golden_events.csv", dtype=str)
    events["event_seq"] = events["event_seq"].astype(int)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    return _with_attributes(events)


def _events(rows: list[tuple[str, str, str]], vendor: dict[str, str] | None = None) -> pd.DataFrame:
    """rows = (case_id, activity, UTC timestamp); event_seq = position in the list."""
    frame = pd.DataFrame(rows, columns=["case_id", "activity", "timestamp"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["event_seq"] = np.arange(len(frame))
    frame["purchasing_document"] = frame["case_id"].str.split("_").str[0]
    frame["vendor"] = frame["case_id"].map(vendor or {}).fillna("v1")
    frame["item_category"] = "3-way match, invoice before GR"
    return _with_attributes(frame)


def _truncated(events: pd.DataFrame, ts: pd.Timestamp, seq: int) -> pd.DataFrame:
    """The whole log as it stood at (ts, seq): every case cut there, not just one."""
    keep = (events["timestamp"] < ts) | ((events["timestamp"] == ts) & (events["event_seq"] <= seq))
    return events.loc[keep].reset_index(drop=True)


SYNTHETIC = _events(
    [
        ("1_1", "Create Purchase Requisition Item", "2018-03-01T08:00:00Z"),
        ("1_1", "Create Purchase Order Item", "2018-03-01T09:00:00Z"),
        ("1_2", "Create Purchase Order Item", "2018-03-01T09:00:00Z"),
        ("1_1", "Change Price", "2018-03-02T09:00:00Z"),
        ("1_1", "Vendor creates invoice", "2018-03-03T09:00:00Z"),
        ("1_1", "Change Price", "2018-03-04T09:00:00Z"),
        ("2_1", "Create Purchase Order Item", "2018-03-05T09:00:00Z"),
        ("1_1", "Record Goods Receipt", "2018-03-10T09:00:00Z"),
        ("1_2", "Record Invoice Receipt", "2018-03-07T23:30:00Z"),  # Thu in Amsterdam
        ("1_1", "Change Price", "2018-03-11T09:00:00Z"),  # after L1: not counted there
        ("1_1", "Record Invoice Receipt", "2018-03-12T09:00:00Z"),
        ("2_1", "Record Goods Receipt", "2018-03-20T09:00:00Z"),
        ("1_2", "Record Goods Receipt", "2018-03-20T09:00:00Z"),
        ("2_1", "Clear Invoice", "2018-04-20T09:00:00Z"),
    ]
)


def _row(frame: pd.DataFrame, case_id: str) -> pd.Series:
    return frame.loc[frame["case_id"] == case_id].iloc[0]


# --- allowlist (C3) -------------------------------------------------------------------------


@pytest.mark.parametrize("landmark", ft.LANDMARKS)
def test_columns_are_exactly_the_allowlist(landmark: str) -> None:
    out = ft.landmark_features(_golden_events(), landmark, PRIOR)
    assert list(out.columns) == ["case_id", *ft.ALLOWED_FEATURES[landmark]]
    assert out["case_id"].is_unique


@pytest.mark.parametrize("column", ["create_month", "create_ts", "vendor_po_count"])
def test_date_like_columns_are_rejected(column: str) -> None:
    with pytest.raises(ValueError, match="not allowed"):
        ft.check_allowed(["log_value", column], "L2")


def test_later_landmark_features_are_rejected_earlier() -> None:
    with pytest.raises(ValueError, match="not allowed at L0"):
        ft.check_allowed(["price_changes"], "L0")
    with pytest.raises(ValueError, match="not allowed at L1"):
        ft.check_allowed(["ir_weekday"], "L1")


def test_forbidden_activities_map_to_no_feature() -> None:
    names = ft.activity_feature_names(pd.Series(list(ft.FORBIDDEN_ACTIVITIES)))
    assert names.isna().all()


# --- no information from after the landmark (C5) --------------------------------------------


@pytest.mark.parametrize("events", [_golden_events(), SYNTHETIC], ids=["golden", "synthetic"])
@pytest.mark.parametrize("landmark", ft.LANDMARKS)
def test_features_equal_on_log_cut_at_the_landmark(events: pd.DataFrame, landmark: str) -> None:
    full = ft.landmark_features(events, landmark, PRIOR).set_index("case_id")
    anchors = ft.landmark_anchors(events, landmark)
    assert len(anchors) > 0
    for anchor in anchors.itertuples(index=False):
        cut = _truncated(events, anchor.anchor_ts, int(anchor.anchor_seq))
        early = ft.landmark_features(cut, landmark, PRIOR).set_index("case_id")
        pd.testing.assert_series_equal(
            early.loc[anchor.case_id], full.loc[anchor.case_id], check_names=False
        )


@pytest.mark.parametrize("landmark", ft.LANDMARKS)
def test_forbidden_activities_change_nothing(landmark: str) -> None:
    events = _golden_events()
    first = events.sort_values("event_seq").drop_duplicates("case_id")
    noise = pd.concat(
        [first.assign(activity=name) for name in ft.FORBIDDEN_ACTIVITIES], ignore_index=True
    )
    noise["event_seq"] = np.arange(len(noise)) + int(events["event_seq"].max()) + 1
    noisy = pd.concat([events, noise], ignore_index=True)
    pd.testing.assert_frame_equal(
        ft.landmark_features(noisy, landmark, PRIOR), ft.landmark_features(events, landmark, PRIOR)
    )


# --- hand-computed values -------------------------------------------------------------------


def test_activity_counts_stop_at_the_landmark() -> None:
    l0 = _row(ft.landmark_features(SYNTHETIC, "L0", PRIOR), "1_1")
    assert l0["has_requisition"] == 1.0
    assert l0["from_srm"] == 0.0
    l1 = _row(ft.landmark_features(SYNTHETIC, "L1", PRIOR), "1_1")
    assert l1["price_changes"] == 2.0  # the third change is after the GR
    l2 = _row(ft.landmark_features(SYNTHETIC, "L2", PRIOR), "1_1")
    assert l2["price_changes"] == 3.0


def test_po_items_counts_creates_up_to_the_anchor() -> None:
    l0 = ft.landmark_features(SYNTHETIC, "L0", PRIOR).set_index("case_id")["po_items"]
    # same minute, file order: item 1 sees itself, item 2 sees both (B9 2.6)
    assert l0.to_dict() == {"1_1": 1.0, "1_2": 2.0, "2_1": 1.0}
    assert _row(ft.landmark_features(SYNTHETIC, "L1", PRIOR), "1_1")["po_items"] == 2.0


def test_gr_lag_uses_vendor_grs_strictly_before() -> None:
    l1 = ft.landmark_features(SYNTHETIC, "L1", PRIOR).set_index("case_id")["gr_lag_vs_vendor"]
    lag_1 = np.log1p(9.0)  # 1_1: Create 03-01 09:00 -> GR 03-10 09:00
    # 1_1 is the vendor's first GR: the norm is the prior
    assert l1["1_1"] == pytest.approx(lag_1 - PRIOR)
    # 2_1 and 1_2 receive at the same minute: each sees 1_1 only, not the other
    norm = (lag_1 + ft.GR_LAG_SMOOTHING * PRIOR) / (1 + ft.GR_LAG_SMOOTHING)
    assert l1["2_1"] == pytest.approx(np.log1p(15.0) - norm)
    assert l1["1_2"] == pytest.approx(np.log1p(19.0) - norm)


def test_l2_invoice_before_gr_and_amsterdam_weekday() -> None:
    l2 = ft.landmark_features(SYNTHETIC, "L2", PRIOR).set_index("case_id")
    # 1_2: IR on Wed 23:30 UTC = Thu 00:30 in Amsterdam, before its GR
    assert l2.loc["1_2", "ir_weekday"] == 3
    assert l2.loc["1_2", "ir_before_gr"] == 1.0
    assert l2.loc["1_2", "gr_lag_vs_vendor"] == 0.0
    # 1_1: GR on 03-10, IR on Mon 03-12
    assert l2.loc["1_1", "ir_weekday"] == 0
    assert l2.loc["1_1", "ir_before_gr"] == 0.0
    # by the IR its own GR (03-10) is vendor history, known strictly before the anchor
    lag_1 = np.log1p(9.0)
    norm = (lag_1 + ft.GR_LAG_SMOOTHING * PRIOR) / (1 + ft.GR_LAG_SMOOTHING)
    assert l2.loc["1_1", "gr_lag_vs_vendor"] == pytest.approx(lag_1 - norm)


def test_rare_activities_are_dropped() -> None:
    train = pd.DataFrame({name: np.zeros(200) for name in ft.ACTIVITY_FEATURES})
    train.loc[:1, "has_ses"] = 1.0  # 2 / 200 = 1%: kept
    train.loc[:0, "price_changes"] = 3.0  # 1 / 200 = 0.5%: dropped
    assert ft.frequent_activity_features(train, "L1") == ["has_ses"]
    assert ft.frequent_activity_features(train, "L0") == []


def test_gr_prior_needs_a_gr() -> None:
    with pytest.raises(ValueError, match="no GR"):
        ft.gr_lag_prior(SYNTHETIC.loc[SYNTHETIC["activity"] != ft.GOODS_RECEIPT])
