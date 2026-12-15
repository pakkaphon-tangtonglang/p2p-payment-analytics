"""Landmark models (decision log C2, C4, C6, B10): encoding learned on train only, the C6
selection rule, scoring, and the AFT adapter."""

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from p2p.ml import features as ft
from p2p.ml import landmark_models as lm
from p2p.ml.survival_adapters import (
    AFT_FAMILIES,
    SurvivalGrid,
    aft_best,
    auc_and_brier,
    km_curve,
    xgbse_bins,
)

BEFORE_GR = "3-way match, invoice before GR"


def _raw(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Raw L2 rows as with_raw_features returns them."""
    frame = pd.DataFrame(
        {
            "case_id": [f"{i}_1" for i in range(n)],
            "purchasing_document": [str(i // 2) for i in range(n)],
            "item_category": np.where(np.arange(n) % 3 == 0, lm.AFTER_GR, BEFORE_GR),
            "t": rng.exponential(40.0, n) + 0.5,
            "event": rng.random(n) < 0.7,
            "vendor": "v1",
            "vendor_slow_rate": rng.random(n),
            "log_value": rng.normal(5.0, 1.0, n),
            "po_items": rng.integers(1, 5, n).astype(float),
            "spend_area": np.where(np.arange(n) % 4 == 0, "B", "A"),
            "document_type": "Standard PO",
            "company": "c1",
            "gr_lag_vs_vendor": rng.normal(0.0, 1.0, n),
            "ir_before_gr": (rng.random(n) < 0.2).astype(float),
            "ir_weekday": rng.integers(0, 5, n),
        }
    )
    for name in ft.ACTIVITY_FEATURES:
        frame[name] = 0.0
    frame.loc[: n // 10, "order_confirmed"] = 1.0
    frame.loc[0, "price_changes"] = 4.0  # one row: below 1%, dropped
    return frame


# --- encoding --------------------------------------------------------------------------------


def test_dummy_levels_skip_reference_and_rare() -> None:
    values = pd.Series(["a"] * 60 + ["b"] * 30 + ["c"] * 9 + ["d"] * 1 + ["e"] * 0)
    # a = reference; d has 1/100 = 1%: kept; nothing below 1%
    assert lm.dummy_levels(values) == ["b", "c", "d"]
    rare = pd.Series(["a"] * 999 + ["z"])
    assert lm.dummy_levels(rare) == []


def test_dummy_levels_are_capped() -> None:
    values = pd.Series([f"x{i:02d}" for i in range(20) for _ in range(20 - i)])
    assert len(lm.dummy_levels(values)) == lm.MAX_DUMMIES


def test_encoder_learns_levels_on_train_only() -> None:
    rng = np.random.default_rng(1)
    train = _raw(400, rng)
    encoder = lm.fit_encoder(train, "L2")
    names = encoder.names
    assert "spend_area=B" in names
    assert "order_confirmed" in names
    assert "log_price_changes" not in names  # 1 / 400 rows < 1%
    assert "document_type=Standard PO" not in names  # one level = reference only
    evaluate = _raw(50, rng).assign(spend_area="NEW")  # a level train never saw
    encoded = lm.encode(encoder, evaluate)
    assert (encoded["spend_area=B"] == 0.0).all()
    assert list(encoded.columns) == [*lm.ID_COLUMNS, *names]


def test_encoder_sources_are_allowlisted() -> None:
    encoder = lm.fit_encoder(_raw(400, np.random.default_rng(2)), "L2")
    ft.check_allowed(sorted({column.source for column in encoder.columns}), "L2")
    l0 = lm.fit_encoder(_raw(400, np.random.default_rng(2)), "L0")
    assert not any(name.startswith(("ir_", "gr_lag")) for name in l0.names)


# --- selection (C6) --------------------------------------------------------------------------


def _comparisons(spec: dict[tuple[str, str], list[tuple[float, float]]]) -> pd.DataFrame:
    """spec[(base, candidate)] = [(c_lo, mae_lo) for fold 2, for fold 3]."""
    rows = [
        {
            "fold": fold,
            "landmark": "L0",
            "base": base,
            "candidate": candidate,
            "c_gain_lo": c_lo,
            "mae_gain_lo": mae_lo,
            "leak_alarm": False,
        }
        for (base, candidate), folds in spec.items()
        for fold, (c_lo, mae_lo) in zip(lm.SELECTION_FOLDS, folds, strict=True)
    ]
    return pd.DataFrame(rows)


WIN = (0.01, 0.02)
LOSE = (-0.01, 0.02)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (
            {("km", "cox"): [WIN, WIN], ("km", "aft"): [LOSE, LOSE], ("cox", "aft"): [LOSE, LOSE]},
            "cox",
        ),
        # the CI touches 0 in one fold -> keep KM (C6 "ตรวจด้วย")
        (
            {
                ("km", "cox"): [WIN, (0.0, 0.05)],
                ("km", "aft"): [LOSE, LOSE],
                ("cox", "aft"): [LOSE, LOSE],
            },
            "km",
        ),
        (
            {
                ("km", "cox"): [WIN, (0.02, -0.001)],
                ("km", "aft"): [LOSE, LOSE],
                ("cox", "aft"): [LOSE, LOSE],
            },
            "km",
        ),
        # AFT must beat Cox, not just KM
        (
            {("km", "cox"): [WIN, WIN], ("km", "aft"): [WIN, WIN], ("cox", "aft"): [LOSE, WIN]},
            "cox",
        ),
        ({("km", "cox"): [WIN, WIN], ("km", "aft"): [WIN, WIN], ("cox", "aft"): [WIN, WIN]}, "aft"),
        # Cox fails, AFT clearly beats KM
        (
            {("km", "cox"): [LOSE, WIN], ("km", "aft"): [WIN, WIN], ("cox", "aft"): [LOSE, LOSE]},
            "aft",
        ),
    ],
)
def test_choose_model(
    spec: dict[tuple[str, str], list[tuple[float, float]]], expected: str
) -> None:
    assert lm.choose_model(_comparisons(spec)) == expected


def test_a_missing_fold_keeps_km() -> None:
    rows = _comparisons({("km", "cox"): [WIN, WIN]})
    assert lm.choose_model(rows.loc[rows["fold"] == 2]) == "km"


def test_leak_alarm_blocks_a_model() -> None:
    rows = _comparisons({("km", "cox"): [WIN, WIN]})
    rows.loc[1, "leak_alarm"] = True
    assert lm.choose_model(rows) == "km"


# --- scoring ---------------------------------------------------------------------------------


def _frame(t: npt.NDArray[np.float64], event: npt.NDArray[np.bool_]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t": t,
            "event": event,
            "item_category": BEFORE_GR,
            "purchasing_document": [str(i) for i in range(len(t))],
        }
    )


def test_horizons_stop_at_90_days() -> None:
    assert lm.HORIZONS.max() <= 90.0  # B10: no model output past day 90
    assert lm.FOLD_TAU in lm.HORIZONS
    assert lm.TEST_TAU in lm.HORIZONS


def test_km_predictions_match_the_curve() -> None:
    rng = np.random.default_rng(3)
    train = _frame(rng.exponential(50.0, 500) + 1, rng.random(500) < 0.8)
    evaluate = _frame(np.array([10.0, 20.0]), np.array([True, False]))
    prediction = lm.km_predict(train, evaluate)
    curve = km_curve(train["t"].to_numpy(dtype=float), train["event"].to_numpy(dtype=bool))
    np.testing.assert_allclose(prediction.p_paid[0], 1.0 - curve.at(lm.HORIZONS))
    assert np.all(np.diff(prediction.p_paid[0]) >= 0)


def test_equal_predictions_give_zero_gain() -> None:
    rng = np.random.default_rng(4)
    train = _frame(rng.exponential(30.0, 300) + 1, rng.random(300) < 0.7)
    evaluate = _frame(rng.exponential(30.0, 200) + 1, rng.random(200) < 0.7)
    ref = lm.make_reference(train, evaluate, 60.0)
    p = lm.km_predict(train, evaluate)
    noisy = lm.SurvivalPrediction(p.p_paid + rng.normal(0, 0.01, p.p_paid.shape), p.median)
    draws = [np.ones(200, dtype=np.int64), rng.poisson(1.0, 200).astype(np.int64)]
    rows = lm.compare_models(ref, dict.fromkeys(lm.CANDIDATES, noisy), draws)
    for row in rows:
        assert row["c_gain"] == 0.0
        assert row["mae_gain"] == 0.0
        assert row["c_gain_lo"] == row["c_gain_hi"] == 0.0


def test_follow_up_shorter_than_tau_is_refused() -> None:
    short = _frame(np.array([5.0, 40.0]), np.array([True, False]))
    with pytest.raises(ValueError, match="shorter than tau"):
        lm.make_reference(short, short, 60.0)


def test_within_days_counts_paid_items_in_the_window() -> None:
    t = np.array([10.0, 50.0, 95.0, 30.0, 88.0, 70.0])
    event = np.array([True, True, True, False, True, True])
    ref = lm.Reference(t, event, np.zeros(6), t, np.ones(6), 60.0)
    # 6 days off · 10 off · outside the window · censored · 200 clipped to 90 = 2 off · 20 off
    median = np.array([16.0, 60.0, 10.0, 30.0, 200.0, 50.0])
    prediction = lm.SurvivalPrediction(np.zeros((6, 3)), median)
    assert lm.within_days_share(ref, prediction) == 0.5


def test_two_way_is_refused_by_the_models() -> None:
    rng = np.random.default_rng(5)
    raw = _raw(100, rng)
    raw.loc[0, "item_category"] = "2-way match"
    encoder = lm.fit_encoder(raw, "L0")
    data = lm.LandmarkData("L0", lm.encode(encoder, raw), lm.encode(encoder, raw), encoder)
    with pytest.raises(ValueError, match="C2"):
        lm.fit_all(data)


# --- adapters --------------------------------------------------------------------------------


def test_aft_picks_the_generating_family() -> None:
    rng = np.random.default_rng(6)
    n = 3000
    x = rng.normal(size=n)
    t = 30.0 * np.exp(0.5 * x) * rng.weibull(2.0, n)  # Weibull AFT
    censor = rng.uniform(20.0, 120.0, n)
    frame = pd.DataFrame({"x": x, "t": np.minimum(t, censor), "event": t <= censor})
    frame.loc[0, "t"] = 0.0  # a payment in the landmark's minute must not break the fit
    fit = aft_best(frame, frame.head(5), ["x"], "t", "event", lm.HORIZONS, 0.0)
    assert set(fit.aic) == set(AFT_FAMILIES)
    assert fit.family == "weibull"
    assert fit.p_paid.shape == (5, len(lm.HORIZONS))
    assert np.all(np.diff(fit.p_paid, axis=1) >= 0)
    assert np.all((fit.p_paid >= 0) & (fit.p_paid <= 1))


def test_auc_brier_reward_a_good_score() -> None:
    rng = np.random.default_rng(7)
    t = rng.exponential(40.0, 800) + 1
    event = rng.random(800) < 0.8
    times = np.array([30.0, 60.0])
    good = np.column_stack([np.exp(-t / 30.0), np.exp(-t / 60.0)])  # sooner -> higher
    flat = np.full((800, 2), 0.5)
    sharp = auc_and_brier(t, event, good, times)
    blunt = auc_and_brier(t, event, flat, times)
    assert np.all(sharp.auc > 0.9)
    np.testing.assert_allclose(blunt.auc, 0.5)
    assert np.all(blunt.brier > 0.2)


def test_brier_weights_censoring_of_the_scored_set() -> None:
    """A test set followed for a short time is heavily censored late. The true survival curve
    must score about S(1 - S): the inverse weights must come from this set's censoring. With
    the censoring of a long-followed train set the weights were too small (re-audit B1)."""
    rng = np.random.default_rng(11)
    n = 40_000
    paid = rng.exponential(40.0, n)
    follow_up = rng.uniform(0.0, 100.0, n)  # like the test period: short, so late censoring
    t = np.minimum(paid, follow_up)
    event = paid <= follow_up
    times = np.array([30.0, 60.0])
    truth = np.exp(-times / 40.0)
    p_paid = np.tile(1.0 - truth, (n, 1))
    metrics = auc_and_brier(t, event, p_paid, times)
    np.testing.assert_allclose(metrics.brier, truth * (1.0 - truth), atol=0.01)


def test_every_pair_runs_from_the_simpler_model() -> None:
    order = {name: i for i, name in enumerate(lm.CANDIDATES)}
    assert len(lm.PAIRS) == 6
    assert all(order[base] < order[candidate] for base, candidate in lm.PAIRS)


def test_grid_median_and_survival_grid() -> None:
    times = np.array([5.0, 10.0, 15.0])
    survival = np.array([[0.9, 0.5, 0.2], [0.95, 0.9, 0.8], [1.0, 1.0, 1.0]])
    median = lm.grid_median(times, survival)
    assert median[0] == 10.0
    assert median[1] == pytest.approx(0.5 * 15.0 / 0.2)  # extended through the last point
    assert np.isinf(median[2])
    grid = SurvivalGrid(times, survival)
    np.testing.assert_allclose(grid.at(np.array([4.0, 12.0, 99.0])), [1.0, 0.9, 1.0])


def test_xgbse_bins_stay_inside_the_events() -> None:
    durations = np.arange(1.0, 101.0)
    bins = xgbse_bins(durations, np.ones(100, dtype=bool))
    assert bins[0] == 5.0
    assert bins[-1] <= np.quantile(durations, 0.99)
    assert np.all(np.diff(bins) == 5.0)


def test_test_tau_falls_back_to_the_longest_followed_horizon() -> None:
    long = _frame(np.array([5.0, 120.0]), np.array([True, False]))
    short = _frame(np.array([5.0, 79.0]), np.array([True, False]))
    assert lm.usable_tau(long, long, 90.0) == 90.0
    assert lm.usable_tau(long, short, 90.0) == 60.0  # 79 days: 90 does not fit, 60 does
    with pytest.raises(ValueError, match="shorter than every horizon"):
        lm.usable_tau(long, _frame(np.array([5.0, 20.0]), np.array([True, False])), 90.0)


def test_tau_falls_back_when_few_items_are_still_followed() -> None:
    # E2 rev.: 100 items, censored in a wave between day 40 and 70 -> G(90) = 0.1 < 0.2
    rng = np.random.default_rng(4)
    t = np.concatenate([rng.uniform(40.0, 70.0, 90), np.full(10, 120.0)])
    event = np.zeros(100, dtype=bool)
    event[::10] = True
    frame = _frame(t, event)
    assert lm.censoring_survival(frame, 90.0) < lm.MIN_CENSORING_SURVIVAL
    assert lm.censoring_survival(frame, 60.0) >= lm.MIN_CENSORING_SURVIVAL  # wave 2/3 through
    assert lm.usable_tau(frame, frame, 90.0) == 60.0  # followed to 120, but G(90) is too low


def test_time_metrics_skip_horizons_past_the_shortest_category() -> None:
    rng = np.random.default_rng(3)
    n = 400
    t = rng.exponential(30.0, n)
    frame = pd.DataFrame(
        {
            "t": t,
            "event": rng.random(n) < 0.7,
            "item_category": np.where(np.arange(n) < 200, "a", "b"),
        }
    )
    frame.loc[frame["item_category"] == "b", "t"] = frame["t"].clip(upper=79.0)
    frame.loc[frame.index[-1], "t"] = 79.0
    frame.loc[frame.index[0], "t"] = 150.0
    p_paid = np.column_stack([1 - np.exp(-h / 30.0) * np.ones(n) for h in lm.HORIZONS])
    prediction = lm.SurvivalPrediction(p_paid, np.full(n, 20.0))
    out = lm.time_metrics(frame, prediction)
    assert np.isnan(out["auc_90"]) and np.isnan(out["brier_90"])  # category b stops at day 79
    assert not np.isnan(out["auc_60"])
