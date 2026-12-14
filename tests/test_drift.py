"""Fixed vs monthly retraining (p2p.ml.drift)."""

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from p2p.ml import drift as dr
from p2p.ml import landmark_models as lm


def _frame(t: npt.NDArray[np.float64], event: npt.NDArray[np.bool_]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t": t,
            "event": event,
            "item_category": "3-way match, invoice before GR",
            "purchasing_document": [str(i) for i in range(len(t))],
        }
    )


def test_month_starts_cover_both_ends() -> None:
    starts = dr.month_starts(
        pd.Timestamp("2018-04-01", tz="UTC"), pd.Timestamp("2018-06-01", tz="UTC")
    )
    assert [s.strftime("%Y-%m-%d") for s in starts] == ["2018-04-01", "2018-05-01", "2018-06-01"]
    assert dr.LAST_COHORT + pd.DateOffset(months=1) <= pd.Timestamp("2018-10-11", tz="UTC")


def test_cohort_and_window_use_the_po_create_month() -> None:
    created = pd.to_datetime(
        ["2018-03-31 23:59", "2018-04-01 00:00", "2018-04-30 23:59", "2018-05-01 00:00"], utc=True
    )
    outcomes = pd.DataFrame({"case_id": ["a", "b", "c", "d"], "po_first_create_ts": created})
    april = dr.cohort(outcomes, pd.Timestamp("2018-04-01", tz="UTC"))
    assert april["case_id"].tolist() == ["b", "c"]
    window = dr.recent(outcomes, pd.Timestamp("2018-05-01", tz="UTC"), 1)
    assert window["case_id"].tolist() == ["b", "c", "d"]


def test_fixed_has_zero_gain_and_equal_strategies_tie() -> None:
    rng = np.random.default_rng(5)
    train = _frame(rng.exponential(20.0, 300) + 1, rng.random(300) < 0.8)
    evaluate = _frame(rng.exponential(20.0, 200) + 1, rng.random(200) < 0.8)
    ref = lm.make_reference(train, evaluate, 30.0)
    p = lm.km_predict(train, evaluate)
    noisy = lm.SurvivalPrediction(p.p_paid + rng.normal(0, 0.01, p.p_paid.shape), p.median)
    draws = [np.ones(200, dtype=np.int64), rng.poisson(1.0, 200).astype(np.int64)]
    predictions = dict.fromkeys(dr.STRATEGIES, noisy)
    rows = dr.gains_vs_fixed(ref, predictions, dict.fromkeys(dr.STRATEGIES, 300), draws, {})
    for row in rows:
        assert row["c_gain_vs_fixed"] == 0.0
        assert row["c_gain_lo"] == row["c_gain_hi"] == 0.0


def test_verdict_counts_cohorts() -> None:
    table = pd.DataFrame(
        {
            "strategy": ["monthly, all history"] * 3,
            "c_gain_lo": [0.01, -0.05, -0.01],
            "c_gain_hi": [0.03, -0.01, 0.02],
        }
    )
    text = dr.verdict(table, "monthly, all history")
    assert text == "better in 1, worse in 1, unclear in 1 of 3 cohorts"


def test_a_cutoff_without_thresholds_is_refused() -> None:
    # 2018-04-01 had no P75 yet: the "fixed" model silently lost its vendor slow rate (B2)
    empty = pd.DataFrame({"item_category": [], "p75_days": []})
    with pytest.raises(ValueError, match="no P75 threshold"):
        dr.require_thresholds(empty, pd.Timestamp("2018-04-01T00:00:00Z"))
    dr.require_thresholds(
        pd.DataFrame({"item_category": ["a"], "p75_days": [100.0]}), dr.FIRST_COHORT
    )
