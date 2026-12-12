"""A vendor-history baseline: each vendor's own Kaplan-Meier curve on the train set.

The main test compares the selected models with Kaplan-Meier per item category, which is
nearly one curve for everyone (one category holds most items). The vendor alone explains most
of the variance in payment time (signal check), so the honest question is what the models add
over simply looking up the vendor's history. A vendor with fewer than MIN_VENDOR_ITEMS train
rows at the landmark gets its category's curve. On the selection folds this baseline beats the
selected models at every landmark (reports/vendor_baseline_folds.md), so the API answers with
it first (decision E6); `history_curves` is what the serving bundle stores.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from p2p.ml.landmark_models import HORIZONS, SurvivalPrediction
from p2p.ml.signal_check import step_median
from p2p.ml.survival_adapters import km_curve

MIN_VENDOR_ITEMS = 30


@dataclass(frozen=True)
class HistoryCurve:
    """One Kaplan-Meier curve, read at HORIZONS: P(paid within h days) and the median."""

    p_paid: tuple[float, ...]
    median: float  # inf when the curve never reaches 0.5
    n_items: int


def _curve(rows: pd.DataFrame) -> HistoryCurve:
    fit = km_curve(rows["t"].to_numpy(dtype=float), rows["event"].to_numpy(dtype=bool))
    p_paid = tuple(float(p) for p in 1.0 - fit.at(HORIZONS))
    return HistoryCurve(p_paid, step_median(fit.times, fit.heights), len(rows))


def history_curves(
    train: pd.DataFrame, min_items: int = MIN_VENDOR_ITEMS
) -> tuple[dict[str, HistoryCurve], dict[str, HistoryCurve]]:
    """Per vendor with at least `min_items` train rows, and per item category.
    `train` needs t, event, item_category and vendor."""
    counts = train["vendor"].value_counts()
    known = train.loc[train["vendor"].map(counts) >= min_items]
    vendors = {str(v): _curve(rows) for v, rows in known.groupby("vendor", sort=True)}
    categories = {str(c): _curve(rows) for c, rows in train.groupby("item_category", sort=True)}
    return vendors, categories


def vendor_km_predict(
    train: pd.DataFrame, evaluate: pd.DataFrame, min_items: int = MIN_VENDOR_ITEMS
) -> SurvivalPrediction:
    """`train` and `evaluate` need t, event, item_category and vendor."""
    vendors, categories = history_curves(train, min_items)
    p_paid = np.full((len(evaluate), len(HORIZONS)), np.nan)
    median = np.full(len(evaluate), np.nan)
    for i, (vendor, category) in enumerate(
        zip(evaluate["vendor"].astype(str), evaluate["item_category"].astype(str), strict=True)
    ):
        curve = vendors.get(vendor) or categories.get(category)
        if curve is not None:
            p_paid[i] = curve.p_paid
            median[i] = curve.median
    if np.isnan(p_paid).any():
        msg = "an evaluation row has neither enough vendor history nor a train category"
        raise ValueError(msg)
    return SurvivalPrediction(p_paid, median)
