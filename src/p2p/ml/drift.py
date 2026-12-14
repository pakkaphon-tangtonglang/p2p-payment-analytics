"""Does retraining help? Fixed model vs monthly retraining on monthly cohorts before T.

Folds 2 and 3 disagreed (alarm threshold, vendor slow rate), which suggests the process
changes over time. The test is reported once (B4), so this study uses only data before T:

- cohorts = 3-way items whose PO was created in one calendar month, followed to T;
- `fixed` = the model trained once at the start of the first cohort;
- `monthly, all history` = retrained at each cohort's start on every item created before it;
- `monthly, last N months` = retrained at each cohort's start on the last N months only.

Score: Uno's C at tau = COHORT_TAU (the last cohort is followed only a few weeks), and the
gain over `fixed` with a paired PO-bootstrap 95% CI. Each landmark uses its C6 model.
"""

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ml.landmark_models import (
    LandmarkData,
    Reference,
    SurvivalPrediction,
    aft_predict,
    cox_predict,
    km_predict,
    model_scorer,
    xgbse_predict,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

# the first month start whose history reaches a P75 (re-audit B2): before 2018-05-01 no item
# category is followed long enough, so there are no slow labels and no vendor slow rate
FIRST_COHORT = pd.Timestamp("2018-05-01T00:00:00Z")
LAST_COHORT = pd.Timestamp("2018-09-01T00:00:00Z")  # its month ends before T (2018-10-11)
WINDOW_MONTHS = 3
COHORT_TAU = 30.0
STRATEGIES = ("fixed", "monthly, all history", f"monthly, last {WINDOW_MONTHS} months")


def require_thresholds(thresholds: pd.DataFrame, cutoff: pd.Timestamp) -> None:
    """A model trained without P75 thresholds has no vendor slow rate (the encoder drops the
    constant column), so comparing it with models that have one would not be about retraining."""
    if thresholds.empty:
        msg = f"no P75 threshold from data before {cutoff.date()}: start the cohorts later"
        raise ValueError(msg)


def month_starts(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    """First day of every month from `first` to `last` (both month starts, UTC)."""
    starts = pd.date_range(first, last, freq="MS", tz="UTC")
    return [pd.Timestamp(start) for start in starts]


def cohort(outcomes: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Items whose PO was first created in the month starting at `start`."""
    end = start + pd.DateOffset(months=1)
    created = outcomes["po_first_create_ts"]
    return outcomes.loc[(created >= start) & (created < end)].reset_index(drop=True)


def recent(outcomes: pd.DataFrame, cutoff: pd.Timestamp, months: int) -> pd.DataFrame:
    """Train rows whose PO was first created in the `months` before `cutoff`."""
    start = cutoff - pd.DateOffset(months=months)
    return outcomes.loc[outcomes["po_first_create_ts"] >= start].reset_index(drop=True)


def predict(model: str, data: LandmarkData) -> SurvivalPrediction:
    features = data.encoder.names
    if model == "km":
        return km_predict(data.train, data.evaluate)
    if model == "cox":
        return cox_predict(data.train, data.evaluate, features)[0]
    if model == "aft":
        return aft_predict(data.train, data.evaluate, features)[0]
    if model == "xgbse":
        return xgbse_predict(data.train, data.evaluate, features)
    msg = f"unknown model {model!r}"
    raise ValueError(msg)


GAIN_COLUMNS = [
    "landmark",
    "model",
    "cohort",
    "strategy",
    "n_train",
    "n_cohort",
    "c_index",
    "c_gain_vs_fixed",
    "c_gain_lo",
    "c_gain_hi",
]


def gains_vs_fixed(
    ref: Reference,
    predictions: dict[str, SurvivalPrediction],
    n_train: dict[str, int],
    draws: list[IntArray],
    label: dict[str, object],
) -> list[dict[str, object]]:
    """Uno's C of every strategy on one cohort and its paired-bootstrap gain over `fixed`.
    One reference (the cohort itself) for every strategy, so the draws pair up."""
    scorers = {name: model_scorer(ref, prediction) for name, prediction in predictions.items()}
    full = {name: scorer.score(None)[0] for name, scorer in scorers.items()}
    boot = {
        name: np.array([scorer.score(counts)[0] for counts in draws])
        for name, scorer in scorers.items()
    }
    rows: list[dict[str, object]] = []
    for name in predictions:
        gain = boot[name] - boot["fixed"]
        lo, hi = np.quantile(gain, [0.025, 0.975])
        rows.append(
            {
                **label,
                "strategy": name,
                "n_train": n_train[name],
                "n_cohort": len(ref.t),
                "c_index": full[name],
                "c_gain_vs_fixed": full[name] - full["fixed"],
                "c_gain_lo": float(lo),
                "c_gain_hi": float(hi),
            }
        )
    return rows


def verdict(rows: pd.DataFrame, strategy: str) -> str:
    """Plain summary of one strategy over the cohorts: CI above 0 / below 0 / overlapping."""
    part = rows.loc[rows["strategy"] == strategy]
    better = int((part["c_gain_lo"] > 0).sum())
    worse = int((part["c_gain_hi"] < 0).sum())
    unclear = len(part) - better - worse
    return f"better in {better}, worse in {worse}, unclear in {unclear} of {len(part)} cohorts"
