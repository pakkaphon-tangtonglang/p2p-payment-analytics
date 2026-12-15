"""Weekly payment-day intervals: conformalized quantile regression on every open item.

Every Wednesday each open 3-way item gets an 80% interval for the days until its first
payment, from what is known at that moment (its state, age, the vendor's implied payment
terms, the run calendar: payment_runs.snapshot_rows). Days stop at 90 (B10): "not within
90 days" (paid later, deleted, never paid; B3) is the value NOT_WITHIN, so an interval
reaching it reads "from day X, or later".

CQR (Romano, Patterson & Candes, NeurIPS 2019): fit the 10% and 90% conditional quantiles,
then widen both by the margin that makes 80% of a calibration set fall inside. Unlike one
pair of levels for everyone (intervals.py), each item keeps its own width.
"""

import itertools
import math

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]

HORIZON_DAYS = 90.0  # B10
NOT_WITHIN = 91.0  # first payment later than day 90, or none
COVERAGE = 0.8
LOW_QUANTILE = (1.0 - COVERAGE) / 2.0
HIGH_QUANTILE = 1.0 - LOW_QUANTILE
SECONDS_PER_DAY = 86400.0


def days_to_payment(snapshot: pd.Series, paid_ts: pd.Series) -> FloatArray:
    """Days from the snapshot to the first payment; NOT_WITHIN when later than 90 or none."""
    days = (paid_ts - snapshot).dt.total_seconds().to_numpy(dtype=float) / SECONDS_PER_DAY
    if np.nanmin(days, initial=0.0) < 0.0:
        msg = "a payment before its snapshot: the row was not open"
        raise ValueError(msg)
    return np.where(np.isnan(days) | (days > HORIZON_DAYS), NOT_WITHIN, days)


def cqr_margin(low: FloatArray, high: FloatArray, y: FloatArray, coverage: float) -> float:
    """The (1 - alpha) conformity quantile with the finite-sample correction; inf when the
    calibration set is too small for the coverage asked."""
    scores = np.sort(np.maximum(low - y, y - high))
    rank = math.ceil((len(scores) + 1) * coverage)
    return float(scores[rank - 1]) if rank <= len(scores) else math.inf


def group_margins(
    low: FloatArray, high: FloatArray, y: FloatArray, group: pd.Series, coverage: float
) -> dict[str, float]:
    """Mondrian CQR: one margin per group, so each group gets the coverage, not only the
    whole (Vovk et al., Algorithmic Learning in a Random World)."""
    return {
        str(name): cqr_margin(low[index], high[index], y[index], coverage)
        for name, index in group.reset_index(drop=True).groupby(group.to_numpy()).indices.items()
    }


def conformal_interval(
    low: FloatArray, high: FloatArray, margin: float | FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Both ends moved by the margin, kept within [0, NOT_WITHIN]."""
    return (
        np.clip(low - margin, 0.0, NOT_WITHIN),
        np.clip(high + margin, 0.0, NOT_WITHIN),
    )


def interval_summary(y: FloatArray, low: FloatArray, high: FloatArray) -> dict[str, float]:
    """Coverage; median width of the closed intervals (both ends within 90 days); the share
    open above 90; and the median width counted to day 90 for every item."""
    covered = (y >= low) & (y <= high)
    open_above = high >= NOT_WITHIN
    closed_width = (high - low)[~open_above]
    return {
        "n": float(len(y)),
        "coverage": float(covered.mean()),
        "median_width_closed": float(np.median(closed_width)) if len(closed_width) else math.nan,
        "share_open_above": float(open_above.mean()),
        "median_width_to_90": float(np.median(np.minimum(high, HORIZON_DAYS) - low)),
    }


def item_state(rows: pd.DataFrame) -> pd.Series:
    """Where the item stands at the snapshot, for the width-by-state table."""
    weeks_since_ir = rows["days_since_ir"] // 7
    return pd.Series(
        np.select(
            [
                rows["has_ir"] == 0.0,
                weeks_since_ir < 3,
                weeks_since_ir < 8,
            ],
            [
                np.where(rows["has_gr"] == 1.0, "goods received, no invoice", "no invoice yet"),
                "invoice 0-2 weeks ago",
                "invoice 3-7 weeks ago",
            ],
            default="invoice 8+ weeks ago",
        ),
        index=rows.index,
    )


def state_quantiles(
    train_state: pd.Series, train_y: FloatArray, quantile: float
) -> dict[str, float]:
    """Per state cell, the train quantile of the days to payment (the no-model baseline)."""
    frame = pd.DataFrame({"cell": train_state.to_numpy(), "y": train_y})
    return {
        str(cell): float(value)
        for cell, value in frame.groupby("cell")["y"].quantile(quantile).items()
    }


def split_by_po(
    rows: pd.DataFrame, calibration_share: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and calibration rows from the same weeks, split by purchase order: every week's
    shock (how big the coming payment runs are) shows up in the calibration scores, and no
    PO sits on both sides."""
    documents = rows["purchasing_document"].drop_duplicates().sort_values().to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.random(len(documents)) < calibration_share
    in_cal = rows["purchasing_document"].isin(documents[chosen]).to_numpy()
    return rows.loc[~in_cal].reset_index(drop=True), rows.loc[in_cal].reset_index(drop=True)


def disjoint_by_po(
    train: pd.DataFrame, cal: pd.DataFrame, cal_share: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and calibration rows from two random, disjoint groups of POs (train weeks still
    before calibration weeks). An item open in train week w and calibration week w + 7 has
    the same payment day shifted by 7: fit on it, the model has seen the calibration answer,
    the scores come out too small and coverage falls short. Dropping only the shared POs from
    train would leave the items that were paid quickly (open items reach the calibration
    weeks), so the groups are drawn at random over every PO: neither side is biased."""
    documents = np.sort(
        pd.concat([train["purchasing_document"], cal["purchasing_document"]]).unique()
    )
    rng = np.random.default_rng(seed)
    to_cal = documents[rng.random(len(documents)) < cal_share]
    in_cal_train = train["purchasing_document"].isin(to_cal).to_numpy()
    in_cal = cal["purchasing_document"].isin(to_cal).to_numpy()
    return (
        train.loc[~in_cal_train].reset_index(drop=True),
        cal.loc[in_cal].reset_index(drop=True),
    )


def week_blocks(weeks: list[pd.Timestamp], n_blocks: int) -> list[list[pd.Timestamp]]:
    """Consecutive weeks in `n_blocks` blocks of near-equal size, for cross-fitting by week:
    a calibration score then always comes from a model that never saw that week."""
    ordered = sorted(weeks)
    if len(ordered) < n_blocks:
        msg = f"{len(ordered)} weeks cannot fill {n_blocks} blocks"
        raise ValueError(msg)
    edges = np.linspace(0, len(ordered), n_blocks + 1).round().astype(int)
    return [ordered[a:b] for a, b in itertools.pairwise(edges.tolist())]
