"""dynamic_intervals: the 90-day target, the CQR margin and the interval summary."""

import math

import numpy as np
import pandas as pd
import pytest

from p2p.ml.dynamic_intervals import (
    NOT_WITHIN,
    conformal_interval,
    cqr_margin,
    days_to_payment,
    disjoint_by_po,
    group_margins,
    interval_summary,
    item_state,
    split_by_po,
    week_blocks,
)

SNAP = pd.Timestamp("2018-07-04T00:00:00Z")


def test_target_stops_at_90_days_and_counts_no_payment_as_not_within() -> None:
    snapshot = pd.Series([SNAP] * 4)
    paid = pd.Series(
        [
            SNAP + pd.Timedelta(days=10),
            SNAP + pd.Timedelta(days=90),
            SNAP + pd.Timedelta(days=91),
            pd.NaT,
        ],
        dtype="datetime64[ns, UTC]",
    )
    assert days_to_payment(snapshot, paid).tolist() == [10.0, 90.0, NOT_WITHIN, NOT_WITHIN]


def test_a_payment_before_the_snapshot_is_refused() -> None:
    paid = pd.Series([SNAP - pd.Timedelta(days=1)], dtype="datetime64[ns, UTC]")
    with pytest.raises(ValueError, match="not open"):
        days_to_payment(pd.Series([SNAP]), paid)


def test_cqr_margin_is_the_corrected_quantile_of_the_scores() -> None:
    low = np.zeros(9)
    high = np.full(9, 10.0)
    y = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 12.0, 13.0, -3.0, 20.0])
    # scores: -5 x5, 2, 3, 3, 10 -> sorted; rank ceil(10 * 0.8) = 8 -> 3.0
    assert cqr_margin(low, high, y, 0.8) == 3.0
    assert math.isinf(cqr_margin(low[:3], high[:3], y[:3], 0.8))  # rank 4 > 3 scores


def test_cqr_covers_the_calibration_set() -> None:
    rng = np.random.default_rng(0)
    y = rng.exponential(30.0, 2000)
    low, high = np.full(2000, 20.0), np.full(2000, 30.0)  # far too narrow on purpose
    widened = conformal_interval(low, high, cqr_margin(low, high, y, 0.8))
    assert interval_summary(y, *widened)["coverage"] >= 0.8


def test_interval_ends_stay_in_range_and_open_ends_are_counted() -> None:
    low, high = conformal_interval(np.array([2.0, 50.0]), np.array([20.0, 88.0]), 5.0)
    assert low.tolist() == [0.0, 45.0]
    assert high.tolist() == [25.0, NOT_WITHIN]
    summary = interval_summary(np.array([10.0, NOT_WITHIN]), low, high)
    assert summary["coverage"] == 1.0
    assert summary["share_open_above"] == 0.5
    assert summary["median_width_closed"] == 25.0
    assert summary["median_width_to_90"] == pytest.approx((25.0 + 45.0) / 2)


def test_item_state() -> None:
    rows = pd.DataFrame(
        {
            "has_gr": [0.0, 1.0, 1.0, 1.0, 1.0],
            "has_ir": [0.0, 0.0, 1.0, 1.0, 1.0],
            "days_since_ir": [np.nan, np.nan, 3.0, 30.0, 70.0],
        }
    )
    assert item_state(rows).tolist() == [
        "no invoice yet",
        "goods received, no invoice",
        "invoice 0-2 weeks ago",
        "invoice 3-7 weeks ago",
        "invoice 8+ weeks ago",
    ]


def test_group_margins_give_each_group_its_own_coverage() -> None:
    rng = np.random.default_rng(1)
    y = np.concatenate([rng.uniform(8.0, 12.0, 500), rng.uniform(0.0, 80.0, 500)])
    group = pd.Series(["calm"] * 500 + ["wild"] * 500)
    low, high = np.full(1000, 9.0), np.full(1000, 11.0)
    margins = group_margins(low, high, y, group, 0.8)
    assert margins["calm"] < 2.0 < margins["wild"]
    widened = conformal_interval(low, high, group.map(margins).to_numpy(dtype=float))
    for name in ("calm", "wild"):
        index = (group == name).to_numpy()
        assert interval_summary(y[index], widened[0][index], widened[1][index])["coverage"] >= 0.8


def test_split_by_po_keeps_each_po_on_one_side_and_every_week_on_both() -> None:
    rows = pd.DataFrame(
        {
            "purchasing_document": [f"po{i % 40}" for i in range(400)],
            "snapshot": [SNAP + pd.Timedelta(weeks=(i // 40) % 4) for i in range(400)],
        }
    )
    train, cal = split_by_po(rows, 0.25, seed=0)
    assert len(train) + len(cal) == len(rows)
    assert not set(train["purchasing_document"]) & set(cal["purchasing_document"])
    assert set(train["snapshot"]) == set(cal["snapshot"]) == set(rows["snapshot"])
    again = split_by_po(rows, 0.25, seed=0)[1]
    assert again.equals(cal)


def test_week_blocks_cover_every_week_once_in_order() -> None:
    weeks = [SNAP + pd.Timedelta(weeks=i) for i in range(10)]
    blocks = week_blocks(list(reversed(weeks)), 4)
    assert sorted(len(b) for b in blocks) == [2, 2, 3, 3]
    assert [w for b in blocks for w in b] == weeks
    with pytest.raises(ValueError, match="cannot fill"):
        week_blocks(weeks[:3], 4)


def test_disjoint_by_po_puts_each_po_on_one_side_at_random() -> None:
    pos = [f"p{i}" for i in range(400)]
    train = pd.DataFrame({"purchasing_document": pos * 2, "y": 1.0})  # open in two weeks
    cal = pd.DataFrame({"purchasing_document": pos[:300], "y": 2.0})  # 300 still open later
    fit, calibrate = disjoint_by_po(train, cal, 0.5, seed=1)
    assert not set(fit["purchasing_document"]) & set(calibrate["purchasing_document"])
    # random over all POs: about half of the calibration POs and half of train's stay
    assert 0.4 < calibrate["purchasing_document"].nunique() / 300 < 0.6
    assert 0.4 < fit["purchasing_document"].nunique() / 400 < 0.6
