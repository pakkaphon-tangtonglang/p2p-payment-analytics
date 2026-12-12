"""A vendor-history baseline: each vendor's own Kaplan-Meier curve on the train set.

The main test compares the selected models with Kaplan-Meier per item category, which is
nearly one curve for everyone (one category holds most items). The vendor alone explains most
of the variance in payment time (signal check), so the honest question is what the models add
over simply looking up the vendor's history. A vendor with fewer than MIN_VENDOR_ITEMS train
rows at the landmark gets its category's curve.
"""

import numpy as np
import pandas as pd

from p2p.ml.landmark_models import HORIZONS, SurvivalPrediction
from p2p.ml.signal_check import step_median
from p2p.ml.survival_adapters import km_curve

MIN_VENDOR_ITEMS = 30


def vendor_km_predict(
    train: pd.DataFrame, evaluate: pd.DataFrame, min_items: int = MIN_VENDOR_ITEMS
) -> SurvivalPrediction:
    """`train` and `evaluate` need t, event, item_category and vendor."""
    p_paid = np.full((len(evaluate), len(HORIZONS)), np.nan)
    median = np.full(len(evaluate), np.nan)
    counts = train["vendor"].value_counts()
    own = evaluate["vendor"].map(counts).fillna(0).to_numpy() >= min_items
    for category, rows in train.groupby("item_category"):
        curve = km_curve(rows["t"].to_numpy(dtype=float), rows["event"].to_numpy(dtype=bool))
        target = (evaluate["item_category"] == category).to_numpy() & ~own
        p_paid[target] = 1.0 - curve.at(HORIZONS)
        median[target] = step_median(curve.times, curve.heights)
    for vendor, rows in train.loc[train["vendor"].map(counts) >= min_items].groupby("vendor"):
        curve = km_curve(rows["t"].to_numpy(dtype=float), rows["event"].to_numpy(dtype=bool))
        target = (evaluate["vendor"] == vendor).to_numpy()
        p_paid[target] = 1.0 - curve.at(HORIZONS)
        median[target] = step_median(curve.times, curve.heights)
    if np.isnan(p_paid).any():
        msg = "an evaluation row has neither enough vendor history nor a train category"
        raise ValueError(msg)
    return SurvivalPrediction(p_paid, median)
