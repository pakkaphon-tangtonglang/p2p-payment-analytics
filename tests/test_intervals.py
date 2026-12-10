"""Conformal payment-day intervals (p2p.ml.intervals)."""

import numpy as np
import pandas as pd
import pytest

from p2p.ml import intervals as iv

DAYS = iv.GRID_DAYS


def _frame(t: np.ndarray, paid: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"t": t, "event": paid})


def _exponential_cdf(rate: float, n: int) -> np.ndarray:
    return np.tile(1.0 - np.exp(-rate * DAYS), (n, 1))


def _sample(rng: np.random.Generator, n: int, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Exponential payment days, censored at an independent uniform follow-up."""
    time = rng.exponential(1.0 / rate, n)
    follow_up = rng.uniform(20.0, 120.0, n)
    return np.minimum(time, follow_up), time <= follow_up


def test_pit_reads_the_curve_between_days_and_censors_after_day_90() -> None:
    cdf = np.tile(np.linspace(0.0, 0.9, len(DAYS)), (3, 1))  # F rises 0.01 a day
    u, observed = iv.pit_values(cdf, np.array([10.0, 10.5, 120.0]), np.array([True, True, True]))
    assert u == pytest.approx([0.10, 0.105, 0.90])
    assert observed.tolist() == [True, True, False]  # paid after day 90 = censored at 90


def test_day_bounds_first_day_or_open() -> None:
    cdf = np.vstack([np.linspace(0.0, 0.9, len(DAYS)), np.full(len(DAYS), 0.2)])
    assert iv.day_bounds(cdf, 0.5).tolist() == [50.0, np.inf]
    assert iv.day_bounds(cdf, 0.0).tolist() == [0.0, 0.0]


def test_a_true_model_needs_no_correction() -> None:
    rng = np.random.default_rng(1)
    rate, n = 1.0 / 25.0, 6000
    t, paid = _sample(rng, n, rate)
    u, observed = iv.pit_values(_exponential_cdf(rate, n), t, paid)
    curve = iv.pit_curve(u, observed)
    levels = iv.calibrated_levels(curve)
    assert levels.lo == pytest.approx(0.1, abs=0.02)
    assert levels.hi == pytest.approx(0.9, abs=0.03)
    assert iv.estimated_coverage(curve, iv.naive_levels()) == pytest.approx(0.8, abs=0.03)


def test_conformal_levels_repair_a_model_that_is_too_optimistic() -> None:
    rng = np.random.default_rng(2)
    true_rate, model_rate, n = 1.0 / 40.0, 1.0 / 15.0, 6000  # model thinks payments come fast
    cdf = _exponential_cdf(model_rate, n)
    cal_t, cal_paid = _sample(rng, n, true_rate)
    test_t, test_paid = _sample(rng, n, true_rate)
    rows, levels = iv.interval_rows(
        "L0",
        "cox",
        cdf,
        _frame(cal_t, cal_paid),
        cdf,
        _frame(test_t, test_paid),
    )
    naive, conformal = rows
    assert abs(float(naive["coverage_test"]) - 0.8) > 0.1  # the naive interval misses
    assert float(conformal["coverage_test"]) == pytest.approx(0.8, abs=0.04)
    # paid later than the model thinks: F_model(t) is high at the real day -> higher levels
    assert levels.lo > 0.1


def test_unreachable_upper_level_leaves_the_interval_open() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    t, paid = _sample(rng, n, 1.0 / 25.0)
    paid = paid & (rng.random(n) < 0.5)  # half never pays (deleted): U never gets to 0.9
    u, observed = iv.pit_values(_exponential_cdf(1.0 / 25.0, n), t, paid)
    levels = iv.calibrated_levels(iv.pit_curve(u, observed))
    assert np.isinf(levels.hi)
