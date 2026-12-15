"""Payment-day intervals with a coverage that is checked, not assumed (split conformal).

A survival model gives each item a curve F_i(t) = P(paid by day t). Read naively, "between the
10% and the 90% point of F_i" should hold 80% of payments; it does only if the model is
calibrated. The fix, for answers that stop at day 90 (B10):

1. Censoring here is administrative: every item's follow-up (landmark to the data cutoff) is
   known, paid or not. On a calibration set the model never saw, keep only the items followed
   at least 90 days: for them "paid on day t <= 90" or "not paid within 90 days" is known
   exactly, so no censoring model is needed (Candes, Lei & Ren 2023, "Conformalized survival
   analysis", with c0 = the 90-day horizon). Selecting on follow-up selects on the calendar
   date only; the models' inputs hold no date. This assumes the kind of item does not change
   with the calendar inside the calibration window; if it does, Candes et al. weight each
   item by 1 / P(followed 90 days | x), which is not done here.
2. Scores are PIT values U_i = F_i(t_i). An item not paid within 90 days is below any lower
   level never (its interval reads "from day X, or later") and above the upper level exactly
   when F_i(90) reaches it (then its interval closes by day 90 and misses).
3. lo and hi are the conformal order statistics of those scores (each tail <= (1 - COVERAGE)/2,
   finite-sample correction included); hi = inf leaves every interval open above.
4. The interval of a new item is [first day F_i >= lo, first day F_i >= hi]; when F_i never
   reaches hi within day 90 it reads "from day X, or later / never".

Coverage on the test is counted the same way, on the test items followed at least 90 days.
The old estimate (Kaplan-Meier over PIT values) assumed the censoring point in U-space is
independent of U, which fails exactly when the model is miscalibrated for some items.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ml.landmark_models import AFT_PENALIZER, LandmarkData, with_category_flag
from p2p.ml.signal_check import COX_PENALIZER, MAE_HORIZON
from p2p.ml.survival_adapters import (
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
    """U_i = F_i(t_i), linear between whole days; past the last day U_i = F_i(90) and the
    item counts as not paid within 90 days (B10). Returns (U, paid within 90 days)."""
    last = float(days[-1])
    observed = paid & (t <= last)
    clipped = np.clip(t, 0.0, last)
    below = np.clip(np.floor(clipped).astype(np.int64), 0, len(days) - 1)
    above = np.minimum(below + 1, len(days) - 1)
    rows = np.arange(len(t))
    share = clipped - days[below]
    u = cdf[rows, below] + share * (cdf[rows, above] - cdf[rows, below])
    return u, observed


FOLLOW_UP_DAYS = float(MAE_HORIZON)  # c0: followed this long = outcome known to day 90
# "just above F_i(90)": larger than day_bounds' 1e-12 tolerance, so an upper level set by an
# unpaid item leaves that item's interval open
OPEN_ABOVE_NUDGE = 1e-9


@dataclass(frozen=True)
class Levels:
    lo: float
    hi: float  # inf: the interval stays open above


def naive_levels(coverage: float = COVERAGE) -> Levels:
    """What the model's own curve promises: its tail and 1 - tail points."""
    tail = (1.0 - coverage) / 2.0
    return Levels(tail, 1.0 - tail)


def _scores(u: FloatArray, paid90: BoolArray) -> tuple[FloatArray, FloatArray]:
    """(lower-side, upper-side) scores. Not paid within 90 days: never below a lower level;
    above an upper level when F_i(90) reaches it, so just above F_i(90)."""
    return np.where(paid90, u, np.inf), np.where(paid90, u, u + OPEN_ABOVE_NUDGE)


def conformal_levels(u: FloatArray, paid90: BoolArray, coverage: float = COVERAGE) -> Levels:
    """Split-conformal levels from fully followed calibration items: P(U < lo) and
    P(U > hi) are each at most (1 - coverage) / 2 for an exchangeable new item."""
    n = len(u)
    if n == 0:
        msg = "no calibration item is followed the full 90 days"
        raise ValueError(msg)
    tail = (1.0 - coverage) / 2.0
    low_scores, high_scores = (np.sort(s) for s in _scores(u, paid90))
    k_lo = int(np.floor(tail * (n + 1)))
    k_hi = int(np.ceil((1.0 - tail) * (n + 1)))
    lo = float(low_scores[k_lo - 1]) if k_lo >= 1 else 0.0
    hi = float(high_scores[k_hi - 1]) if k_hi <= n else float("inf")
    return Levels(min(lo, 1.0), hi)


def covered(u: FloatArray, paid90: BoolArray, levels: Levels) -> BoolArray:
    """Per fully followed item: is its outcome inside the interval the levels give it?"""
    low_scores, high_scores = _scores(u, paid90)
    return (low_scores >= levels.lo) & (high_scores <= levels.hi)


def followed(follow_up: FloatArray) -> BoolArray:
    """Items whose outcome within 90 days is known: followed at least FOLLOW_UP_DAYS."""
    return follow_up >= FOLLOW_UP_DAYS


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
    "n_test_followed",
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
    """Naive and conformal levels and their coverage on the fully followed items of the
    calibration and test sets. Both frames need `t`, `event` and `follow_up` (days from the
    landmark to the set's cutoff)."""
    sets: dict[str, tuple[FloatArray, BoolArray]] = {}
    for name, cdf, frame in (("cal", cdf_cal, cal), ("test", cdf_test, test)):
        keep = followed(frame["follow_up"].to_numpy(dtype=float))
        u, paid90 = pit_values(
            cdf[keep],
            frame["t"].to_numpy(dtype=float)[keep],
            frame["event"].to_numpy(dtype=bool)[keep],
        )
        sets[name] = (u, paid90)
    conformal = conformal_levels(sets["cal"][0], sets["cal"][1], coverage)
    rows: list[dict[str, object]] = []
    for name, levels in (("model's own", naive_levels(coverage)), ("conformal", conformal)):
        lower = day_bounds(cdf_test, levels.lo)
        upper = (
            np.full(len(test), np.inf) if np.isinf(levels.hi) else day_bounds(cdf_test, levels.hi)
        )
        finite = np.isfinite(upper) & np.isfinite(lower)
        test_hits = covered(sets["test"][0], sets["test"][1], levels)
        rows.append(
            {
                "landmark": landmark,
                "model": model,
                "levels": name,
                "lo": levels.lo,
                "hi": levels.hi,
                "n_calibration": len(sets["cal"][0]),
                "n_test": len(test),
                "n_test_followed": len(test_hits),
                "coverage_calibration": float(
                    covered(sets["cal"][0], sets["cal"][1], levels).mean()
                ),
                "coverage_test": float(test_hits.mean()) if len(test_hits) else float("nan"),
                "median_width_days": float(np.median(upper[finite] - lower[finite]))
                if finite.any()
                else float("nan"),
                "share_open_above": float((~np.isfinite(upper)).mean()),
            }
        )
    return rows, conformal
