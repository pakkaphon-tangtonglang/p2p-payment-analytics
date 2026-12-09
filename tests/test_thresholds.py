"""P75/P90 learning (D-B4): KM read-out, the rev. 1.3 rules, and no data after the cutoff."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from p2p.ml.survival_adapters import km_quantiles
from p2p.ml.thresholds import (
    KM_COLUMNS,
    URGENT_FALLBACK_DAYS,
    choose_thresholds,
    learn_thresholds,
)
from p2p.transform.cases import THRESHOLD_COLUMNS, build_cases_as_of

FIXTURES = Path(__file__).parent / "fixtures"
CUTOFF = pd.Timestamp("2018-10-11T00:00:00Z")
AFTER_GR = "3-way match, invoice after GR"


def _golden_events() -> pd.DataFrame:
    events = pd.read_csv(FIXTURES / "golden_events.csv", dtype=str)
    events["event_seq"] = events["event_seq"].astype(int)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    return events


# --- Kaplan-Meier read-out ---------------------------------------------------------------


def test_km_quantile_is_first_time_curve_reaches_the_share() -> None:
    # all paid on days 1..4: S = 0.75, 0.50, 0.25, 0.00 -> 75% paid by day 3, 90% by day 4
    slow, urgent = km_quantiles(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([True, True, True, True]), [0.75, 0.90]
    )
    assert (slow.days, urgent.days) == (3.0, 4.0)
    assert slow.lowest_survival == 0.0


def test_km_quantile_not_reached_is_none_with_where_the_curve_stops() -> None:
    # paid day 1 and 2 (S = 0.75, 0.5), the rest censored: never 75% paid
    (slow,) = km_quantiles(
        np.array([1.0, 2.0, 2.0, 5.0]), np.array([True, True, False, False]), [0.75]
    )
    assert slow.days is None
    assert slow.lowest_survival == pytest.approx(0.5)


def test_km_censored_items_count_as_unpaid_not_dropped() -> None:
    # if censored items were dropped, 75% would be paid by day 3; with them KM never gets there
    durations = np.array([1.0, 2.0, 3.0, 10.0, 10.0, 10.0])
    observed = np.array([True, True, True, False, False, False])
    (slow,) = km_quantiles(durations, observed, [0.75])
    assert slow.days is None


# --- D-B4 rev. 1.3 rules -----------------------------------------------------------------


def _km_table(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(cat, 100, 50, p75, p90, 0.2) for cat, p75, p90 in rows], columns=KM_COLUMNS
    )


def test_choose_thresholds_rules() -> None:
    km = _km_table(
        [
            ("both reached", 60.0, 100.0),
            ("P90 not reached", 70.0, np.nan),
            ("P75 not reached", np.nan, np.nan),
        ]
    )
    chosen = choose_thresholds(km).set_index("item_category")
    assert list(chosen.reset_index().columns) == THRESHOLD_COLUMNS
    assert chosen.loc["both reached"].tolist() == [60.0, 100.0]
    assert chosen.loc["P90 not reached"].tolist() == [70.0, URGENT_FALLBACK_DAYS]
    # no P75 -> no "slow" and no urgent label: the category is left out
    assert "P75 not reached" not in chosen.index


def test_chosen_thresholds_are_always_finite() -> None:
    # guardrail 6b: an unreached quantile must never reach the labels as inf/NaN
    km = _km_table([("a", 60.0, np.nan), ("b", np.nan, 90.0), ("c", 1.0, 2.0)])
    values = choose_thresholds(km)[["p75_days", "p90_days"]].to_numpy(dtype=float)
    assert np.isfinite(values).all()


# --- training view as of the cutoff (glossary "วันตัด T") --------------------------------


def _events(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    events = pd.DataFrame(rows, columns=["case_id", "activity", "timestamp"])
    events["event_seq"] = np.arange(1, len(events) + 1)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    events["item_category"] = AFTER_GR
    events["vendor"] = "vendorID_0001"
    events["purchasing_document"] = events["case_id"].str.slice(0, 10)
    events["item_type"] = "Standard"
    return events


def test_view_as_of_cutoff_hides_what_happened_later() -> None:
    events = _events(
        [
            # paid after T -> still unpaid at T: censored at T
            ("4500000001_00001", "Create Purchase Order Item", "2018-09-01T00:00:00Z"),
            ("4500000001_00001", "Clear Invoice", "2018-10-20T00:00:00Z"),
            # deleted before T, reactivated after T -> deleted as of T: censored at the delete
            ("4500000002_00001", "Create Purchase Order Item", "2018-09-01T00:00:00Z"),
            ("4500000002_00001", "Delete Purchase Order Item", "2018-09-11T00:00:00Z"),
            ("4500000002_00001", "Reactivate Purchase Order Item", "2018-10-15T00:00:00Z"),
            # paid before T -> observed
            ("4500000003_00001", "Create Purchase Order Item", "2018-09-01T00:00:00Z"),
            ("4500000003_00001", "Clear Invoice", "2018-09-21T00:00:00Z"),
            # created after T -> not in the training view at all
            ("4500000004_00001", "Create Purchase Order Item", "2018-10-12T00:00:00Z"),
        ]
    )
    with duckdb.connect() as con:
        build_cases_as_of(con, events, CUTOFF)
        cases = (
            con.sql("SELECT case_id, duration_days, event_observed, deleted_for_real FROM cases")
            .df()
            .set_index("case_id")
        )
    assert "4500000004_00001" not in cases.index
    assert cases.loc["4500000001_00001"].tolist() == [40.0, 0, False]
    assert cases.loc["4500000002_00001"].tolist() == [10.0, 0, True]
    assert cases.loc["4500000003_00001"].tolist() == [20.0, 1, False]


def test_thresholds_ignore_everything_after_the_cutoff() -> None:
    # D-B4 "ตรวจด้วย": change or drop every event at/after T -> the same thresholds
    events = _golden_events()
    later = events["timestamp"] >= CUTOFF
    assert later.any(), "fixture must have events after the cutoff for this test to mean much"
    shifted = events.copy()
    shifted.loc[later, "timestamp"] += pd.Timedelta(days=30)
    truncated = events.loc[~later].reset_index(drop=True)

    base_thresholds, base_km = learn_thresholds(events, CUTOFF)
    for variant in (shifted, truncated):
        thresholds, km = learn_thresholds(variant, CUTOFF)
        pd.testing.assert_frame_equal(thresholds, base_thresholds)
        pd.testing.assert_frame_equal(km, base_km)


def test_km_quantile_counts_an_exact_share_despite_float_rounding() -> None:
    # 8 items paid one by one: S after the 6th = 7/8 * 6/7 * ... * 2/3 = 0.25 on paper, but the
    # float product lands a hair above 0.25; 75% are paid on day 6 all the same
    durations = np.arange(1.0, 9.0)
    observed = np.array([True] * 7 + [False])
    (slow,) = km_quantiles(durations, observed, [0.75])
    assert slow.days == 6.0
