"""Payment-day intervals with a coverage that is checked, not assumed (conformal, CiPOT-style).

A survival model gives each item a curve F_i(t) = P(paid by day t). Read naively, "between the
10% and the 90% point of F_i" should hold 80% of payments; it does only if the model is
calibrated. The fix (Qi et al., "Toward Conditional Distribution Calibration in Survival
Prediction", 2024; Candes et al. 2023 for the censored setting):

1. On a calibration set the model never saw, take each item's PIT value U_i = F_i(t_i).
   A censored item only tells us U_i >= F_i(c_i), so the distribution of U is estimated with
   Kaplan-Meier on (U_i, paid_i).
2. Pick the levels lo, hi that hold COVERAGE of that distribution between them.
3. The interval of a new item is [first day F_i >= lo, first day F_i >= hi]; when F_i never
   reaches hi within day 90 the interval is open ("from day X, or later / never").

Coverage on the test is estimated the same way (Kaplan-Meier of the test PIT values), so
censored items count without being treated as paid or as unpaid. Days stop at 90 (B10):
a payment after day 90 is censored at day 90.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ml.landmark_models import AFT_PENALIZER, LandmarkData, with_category_flag
from p2p.ml.signal_check import COX_PENALIZER, MAE_HORIZON
from p2p.ml.survival_adapters import (
    StepCurve,
    aft_best,
    cox_stratified,
    km_curve,
    xgbse_debiased_bce,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

GRID_DAYS = np.arange(0.0, MAE_HORIZON + 1.0)  # whole days 0..90 (B10)
COVERAGE = 0.8


def survival_on_grid(model: str, data: LandmarkData, days: FloatArray = GRID_DAYS) -> FloatArray:
    """S_i(day) for every evaluation row (rows) and day (columns), `model` fit on data.train."""
    train, evaluate = data.train, data.evaluate
    survival = np.full((len(evaluate), len(days)), np.nan)
    if model == "km":
        for category, rows in train.groupby("item_category"):
            curve = km_curve(rows["t"].to_numpy(dtype=float), rows["event"].to_numpy(dtype=bool))
            target = (evaluate["item_category"] == category).to_numpy()
            survival[target] = curve.at(days)
    elif model == "cox":
        fit = cox_stratified(
            train, evaluate, data.encoder.names, "t", "event", "item_category", COX_PENALIZER
        )
        for category, baseline in fit.baseline_cumhaz.items():
            target = (evaluate["item_category"] == category).to_numpy()
            ratio = np.exp(fit.log_partial_hazard[target])
            survival[target] = np.exp(-np.outer(ratio, baseline.at(days)))
    elif model in ("aft", "xgbse"):
        columns = [*data.encoder.names, "is_after_gr"]
        train, evaluate = with_category_flag(train), with_category_flag(evaluate)
        if model == "aft":
            fit = aft_best(train, evaluate, columns, "t", "event", days, AFT_PENALIZER)
            survival = 1.0 - fit.p_paid
        else:
            grid = xgbse_debiased_bce(train, evaluate, columns, "t", "event")
            survival = np.column_stack([grid.at(np.full(len(evaluate), d)) for d in days])
    else:
        msg = f"unknown model {model!r}"
        raise ValueError(msg)
    if np.isnan(survival).any():
        msg = f"{model}: no survival curve for some rows"
        raise ValueError(msg)
    return survival


def pit_values(
    cdf: FloatArray, t: FloatArray, paid: BoolArray, days: FloatArray = GRID_DAYS
) -> tuple[FloatArray, BoolArray]:
    """U_i = F_i(t_i), linear between whole days; past the last day the item is censored
    there (B10). Returns (U, observed)."""
    last = float(days[-1])
    observed = paid & (t <= last)
    clipped = np.clip(t, 0.0, last)
    below = np.clip(np.floor(clipped).astype(np.int64), 0, len(days) - 1)
    above = np.minimum(below + 1, len(days) - 1)
    rows = np.arange(len(t))
    share = clipped - days[below]
    u = cdf[rows, below] + share * (cdf[rows, above] - cdf[rows, below])
    return u, observed


def pit_curve(u: FloatArray, observed: BoolArray) -> StepCurve:
    """Kaplan-Meier survival of U: P(U > u), censored items count as U >= their value."""
    return km_curve(u, observed)


def _before(curve: StepCurve, u: float) -> float:
    """P(U >= u) = the survival just before u."""
    return float(curve.at(np.array([np.nextafter(u, -np.inf)]))[0])


def cdf_quantile(curve: StepCurve, p: float) -> float:
    """Smallest u with P(U <= u) >= p; inf when the curve never gets there."""
    reached = (1.0 - curve.heights) >= p - 1e-12
    return float(curve.times[reached.argmax()]) if reached.any() else float("inf")


@dataclass(frozen=True)
class Levels:
    lo: float
    hi: float  # inf: the interval stays open above


def calibrated_levels(curve: StepCurve, coverage: float = COVERAGE) -> Levels:
    tail = (1.0 - coverage) / 2.0
    return Levels(cdf_quantile(curve, tail), cdf_quantile(curve, 1.0 - tail))


def naive_levels(coverage: float = COVERAGE) -> Levels:
    """What the model's own curve promises: its tail and 1 - tail points."""
    tail = (1.0 - coverage) / 2.0
    return Levels(tail, 1.0 - tail)


def estimated_coverage(curve: StepCurve, levels: Levels) -> float:
    """P(lo <= U <= hi) under the Kaplan-Meier of U (hi = inf: P(U >= lo))."""
    upper = 0.0 if np.isinf(levels.hi) else float(curve.at(np.array([levels.hi]))[0])
    return _before(curve, levels.lo) - upper


def day_bounds(cdf: FloatArray, level: float, days: FloatArray = GRID_DAYS) -> FloatArray:
    """Per row: first day with F_i(day) >= level; inf when F_i stays below it to the last day."""
    reached = cdf >= level - 1e-12
    first = days[reached.argmax(axis=1)]
    return np.where(reached.any(axis=1), first, np.inf)


INTERVAL_COLUMNS = [
    "landmark",
    "model",
    "levels",
    "lo",
    "hi",
    "n_calibration",
    "n_test",
    "coverage_calibration",
    "coverage_test",
    "median_width_days",
    "share_open_above",
]


def interval_rows(
    landmark: str,
    model: str,
    cdf_cal: FloatArray,
    cal: pd.DataFrame,
    cdf_test: FloatArray,
    test: pd.DataFrame,
    coverage: float = COVERAGE,
) -> tuple[list[dict[str, object]], Levels]:
    """Naive and conformal levels, their estimated coverage on calibration and test."""
    u_cal, obs_cal = pit_values(
        cdf_cal, cal["t"].to_numpy(dtype=float), cal["event"].to_numpy(dtype=bool)
    )
    u_test, obs_test = pit_values(
        cdf_test, test["t"].to_numpy(dtype=float), test["event"].to_numpy(dtype=bool)
    )
    curve_cal, curve_test = pit_curve(u_cal, obs_cal), pit_curve(u_test, obs_test)
    conformal = calibrated_levels(curve_cal, coverage)
    rows: list[dict[str, object]] = []
    for name, levels in (("model's own", naive_levels(coverage)), ("conformal", conformal)):
        lower = day_bounds(cdf_test, levels.lo)
        upper = (
            np.full(len(test), np.inf) if np.isinf(levels.hi) else day_bounds(cdf_test, levels.hi)
        )
        finite = np.isfinite(upper) & np.isfinite(lower)
        rows.append(
            {
                "landmark": landmark,
                "model": model,
                "levels": name,
                "lo": levels.lo,
                "hi": levels.hi,
                "n_calibration": len(cal),
                "n_test": len(test),
                "coverage_calibration": estimated_coverage(curve_cal, levels),
                "coverage_test": estimated_coverage(curve_test, levels),
                "median_width_days": float(np.median(upper[finite] - lower[finite]))
                if finite.any()
                else float("nan"),
                "share_open_above": float((~np.isfinite(upper)).mean()),
            }
        )
    return rows, conformal
