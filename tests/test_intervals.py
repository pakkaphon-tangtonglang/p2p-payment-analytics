"""Conformal payment-day intervals (p2p.ml.intervals)."""

import numpy as np
import pandas as pd
import pytest

from p2p.ml import intervals as iv

DAYS = iv.GRID_DAYS


def _frame(t: np.ndarray, paid: np.ndarray, follow_up: np.ndarray) -> pd.DataFrame:
    """Observed time and event under administrative censoring at `follow_up`."""
    return pd.DataFrame(
        {"t": np.minimum(t, follow_up), "event": paid & (t <= follow_up), "follow_up": follow_up}
    )


def _exponential_cdf(rate: np.ndarray) -> np.ndarray:
    return 1.0 - np.exp(-np.outer(rate, DAYS))


def _items(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Item x in {0, 1}; true payment rate depends on x; a quarter never pays (deleted)."""
    x = rng.integers(0, 2, n)
    true_rate = np.where(x == 1, 1.0 / 15.0, 1.0 / 60.0)
    paid = rng.random(n) < 0.75
    t = np.where(paid, rng.exponential(1.0 / true_rate), np.inf)
    return x, t, paid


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
    n = 8000
    rate = np.full(n, 1.0 / 25.0)
    t = rng.exponential(25.0, n)
    u, paid90 = iv.pit_values(_exponential_cdf(rate), t, t <= 90.0)
    levels = iv.conformal_levels(u, paid90)
    assert levels.lo == pytest.approx(0.1, abs=0.02)
    assert levels.hi == pytest.approx(0.9, abs=0.02)
    assert iv.covered(u, paid90, iv.naive_levels()).mean() == pytest.approx(0.8, abs=0.02)


def test_conformal_repairs_a_model_wrong_in_opposite_ways_for_two_kinds() -> None:
    """The model is too fast for one kind of item and too slow for the other, and most
    calibration items are followed less than 90 days (follow-up set by the calendar, as in the
    log): conformal levels from the fully followed ones still give 80% on the test."""
    rng = np.random.default_rng(2)
    n = 12000
    x, t, paid = _items(rng, n)
    model_rate = np.where(x == 1, 1.0 / 40.0, 1.0 / 20.0)  # true: 1/15 and 1/60
    follow_up = rng.uniform(20.0, 160.0, n)  # calendar: does not depend on x
    cal = _frame(t, paid, follow_up)
    test = _frame(t, paid, np.full(n, 200.0))  # every test item fully followed
    cdf = _exponential_cdf(model_rate)
    rows, _ = iv.interval_rows("L0", "cox", cdf, cal, cdf, test)
    naive, conformal = rows
    assert int(conformal["n_calibration"]) < 0.6 * n  # short follow-up left out, not modelled
    assert float(naive["coverage_test"]) < 0.7  # the model's own 10-90% points miss
    # at least 80%: "not paid within 90 days" is one point that many items share, so the
    # levels cannot split it and coverage may come out above 80% (here about 90%)
    assert float(conformal["coverage_test"]) >= 0.79
    # the fully followed calibration items stand for the test items (exchangeable)
    assert float(conformal["coverage_test"]) == pytest.approx(
        float(conformal["coverage_calibration"]), abs=0.02
    )


def test_items_not_paid_within_90_days_count_correctly() -> None:
    cdf = np.tile(np.linspace(0.0, 0.9, len(DAYS)), (2, 1))  # F(90) = 0.9
    u, paid90 = iv.pit_values(cdf, np.array([95.0, 95.0]), np.array([True, False]))
    assert not paid90.any()
    # open interval (hi above F(90)) covers "later"; one closing at F(90) does not
    assert iv.covered(u, paid90, iv.Levels(0.5, 0.95)).all()
    assert not iv.covered(u, paid90, iv.Levels(0.5, 0.9)).any()


def test_unreachable_upper_level_leaves_the_interval_open() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    paid = rng.random(n) < 0.5  # half never pays (deleted): U never gets to 0.9
    t = np.where(paid, rng.exponential(25.0, n), 200.0)  # followed past day 90
    cdf = _exponential_cdf(np.full(n, 1.0 / 25.0))
    u, paid90 = iv.pit_values(cdf, t, paid & (t <= 90))
    hi = iv.conformal_levels(u, paid90).hi
    assert np.isinf(iv.day_bounds(cdf, hi)).all()  # no day reaches it: "or later"


def test_no_fully_followed_calibration_item_is_an_error() -> None:
    with pytest.raises(ValueError, match="90 days"):
        iv.conformal_levels(np.array([]), np.array([], dtype=bool))
