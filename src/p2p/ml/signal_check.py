"""Signal check (PLAN "Signal check", decision log C1/C2): can 3 features beat Kaplan-Meier at all?

Rules locked in decision log C1 before any result was seen:
- only data before T; every set is censored at its own cutoff, so nothing touches the main test
- folds: train = POs whose first item was created before the fold cutoff (censored there);
  validation = POs created from the cutoff to T (followed up to T)
- Cox with 3 features (time-aware vendor encoding, spend area top-k, log value), one baseline
  per item category, vs Kaplan-Meier per category; 3-way categories only (C2)
- metrics: Uno's C at tau = 60 days and MAE-PO; paired PO-level bootstrap for 95% CIs
- pass = C gain >= 0.03 and MAE gain >= 10% and both CI lower bounds > 0, in folds 2 and 3
- leakage alarm: C > 0.90 or MAE gain > 60%; permuting train outcomes must erase the gain

Amended after the first run (decision log C1, 2026-12-09; the report keeps both readings):
- MAE-PO is scored up to day 90 (B10: the model answers only up to day 90, no median past
  it). Unclipped, the pseudo-observations of censored items are extrapolated far past the
  train follow-up and the score measures that extrapolation, not the model.
- "the permuted refit loses the gain" is a permutation test (Ojala & Garriga 2010): the
  observed gain must beat every null refit, p = (1 + #null >= observed) / (1 + B) <= 0.05.
  A mean of a few refits is too noisy for C, which is scale-free: a null coefficient of any
  size ranks the validation set fully, by a real feature, in a random direction.
- deleted POs: Fine-Gray style, unpaid at risk until the set's cutoff (decision log B3 rev. 1.2)
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ml.concordance import UnoConcordance
from p2p.ml.survival_adapters import (
    StepCurve,
    cox_stratified,
    inverse_censoring_weights,
    km_curve,
    mae_po_surrogates,
)
from p2p.ml.thresholds import SLOW_SHARE, learn_thresholds
from p2p.transform.cases import (
    SPLIT_CUTOFF,
    build_cases,
    build_cases_as_of,
    build_slow_labels,
)

FloatArray = npt.NDArray[np.float64]

FOLD_CUTOFFS = {
    1: pd.Timestamp("2018-03-12T00:00:00Z"),  # report only (C1: KM does not reach the median)
    2: pd.Timestamp("2018-05-19T00:00:00Z"),
    3: pd.Timestamp("2018-07-27T00:00:00Z"),
}
DECIDING_FOLDS = (2, 3)
LOG_START = pd.Timestamp("2018-01-01T00:00:00Z")  # first Create in the log (decision log B6)
TAU_DAYS = 60.0
C_GAIN_MIN = 0.03
MAE_GAIN_MIN = 0.10
LEAK_C = 0.90
LEAK_MAE_GAIN = 0.60
N_BOOTSTRAP = 200
N_PERMUTATIONS = 19  # smallest B with p = 1 / (1 + B) <= PERMUTATION_ALPHA
PERMUTATION_ALPHA = 0.05
SENSITIVITY_PERMUTATIONS = 99  # report only: the verdict keeps N_PERMUTATIONS (C1)
MAE_HORIZON = 90.0  # B10: predictions and MAE-PO surrogates are clipped at day 90
SEED = 2019

THREE_WAY = ("3-way match, invoice before GR", "3-way match, invoice after GR")
LANDMARKS = ("L0", "L1", "L2")

# Feature settings: not fixed in C1, chosen here before the first run (see reports/signal_check.md)
SPEND_TOP_K = 10  # the 10 most common spend areas in the fold's train; the rest = reference
VENDOR_SMOOTHING = 20.0  # pseudo-count pulling a vendor's slow rate toward the prior
SLOW_PRIOR = 1.0 - SLOW_SHARE  # P75 means 25% are still unpaid at P75 by construction
COX_PENALIZER = 0.01  # small L2 so rare spend areas cannot blow up a coefficient

FEATURE_BASE = ["vendor_slow_rate", "log_value"]
TIMESTAMP_DTYPE = "datetime64[ns, UTC]"  # DuckDB returns us, pandas arithmetic ns


def events_before_split(events: pd.DataFrame) -> pd.DataFrame:
    """Every input of the signal check: events strictly before T (C1)."""
    return events.loc[events["timestamp"] < SPLIT_CUTOFF].reset_index(drop=True)


def case_attributes(events: pd.DataFrame) -> pd.DataFrame:
    """One row per case: vendor, document type, spend area, log value of the first Create (L0)."""
    creates = events.loc[events["activity"] == "Create Purchase Order Item"]
    first = creates.sort_values(["timestamp", "event_seq"]).drop_duplicates("case_id")
    spend = first["spend_area"].fillna("").astype(str)
    return pd.DataFrame(
        {
            "case_id": first["case_id"].to_numpy(),
            "vendor": first["vendor"].to_numpy(),
            "document_type": first["document_type"].to_numpy(),
            "spend_area": spend.where(spend != "", "(missing)").to_numpy(),
            "log_value": np.log1p(first["net_worth_eur"].clip(lower=0).to_numpy(dtype=float)),
        }
    )


_OUTCOME_QUERY = """
    SELECT
        case_id, purchasing_document, item_category, create_ts,
        event_observed, duration_days, log_end_days, first_payment_days,
        in_l1 AS in_L1, in_l2 AS in_L2, l1_days, l2_days,
        -- B9 3.7: the PO's first Create over all its items, consignment included
        MIN(create_ts) OVER (PARTITION BY purchasing_document) AS po_first_create_ts,
        in_payment_model
    FROM cases
"""


def _with_fine_gray_time(frame: pd.DataFrame) -> pd.DataFrame:
    """B3 rev. 1.2: a really-deleted PO stays unpaid at risk until the view's cutoff."""
    paid = frame["event_observed"] == 1
    frame["time"] = np.where(paid, frame["duration_days"], frame["log_end_days"])
    frame["event"] = paid
    return frame


def outcomes_as_of(events: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Payment-model items created before `cutoff`, outcome censored at `cutoff`."""
    with duckdb.connect() as con:
        build_cases_as_of(con, events, cutoff)
        frame = con.sql(_OUTCOME_QUERY).df()
    payment = frame.loc[frame["in_payment_model"]].drop(columns="in_payment_model")
    return _with_fine_gray_time(payment.reset_index(drop=True))


def outcomes_full_log(events: pd.DataFrame) -> pd.DataFrame:
    """Payment-model items of the whole log, censored at the log's own end (B6): the main
    test's follow-up. Same columns as outcomes_as_of."""
    with duckdb.connect() as con:
        build_cases(con, events, SPLIT_CUTOFF)
        frame = con.sql(_OUTCOME_QUERY).df()
    payment = frame.loc[frame["in_payment_model"]].drop(columns="in_payment_model")
    return _with_fine_gray_time(payment.reset_index(drop=True))


def slow_labels(
    events: pd.DataFrame, thresholds: pd.DataFrame, as_of: pd.Timestamp = SPLIT_CUTOFF
) -> pd.DataFrame:
    """case_id, known_ts, label: "slower than typical" (B4), known at Create + P75.

    The label is decided on the P75 day (paid by then -> 0; unpaid and not deleted -> 1), so
    every label becomes known at that same moment, fast or slow. Publishing a fast label at its
    payment instead would make the rate count a vendor's past fast items before any slow label
    can exist: early in the log it would measure vendor activity, which C3 forbids.
    Labels known before `as_of` are fixed by events before it.
    """
    with duckdb.connect() as con:
        build_cases_as_of(con, events, as_of)
        build_slow_labels(con, thresholds)
        labels = con.sql(
            """
            SELECT
                cases.case_id,
                cases.create_ts + TO_MICROSECONDS(
                    CAST(ROUND(thresholds.p75_days * 86400e6) AS BIGINT)
                ) AS known_ts,
                case_slow.slow_p75::DOUBLE AS label
            FROM cases
            INNER JOIN case_slow ON cases.case_id = case_slow.case_id
            INNER JOIN thresholds ON cases.item_category = thresholds.item_category
            WHERE case_slow.slow_p75 IS NOT NULL
            ORDER BY cases.case_id
            """
        ).df()
    return labels.loc[labels["known_ts"] < as_of].reset_index(drop=True)


def vendor_slow_rate(
    queries: pd.DataFrame, labels: pd.DataFrame, smoothing: float, prior: float
) -> pd.Series:
    """Per query row (case_id, vendor, create_ts): the vendor's smoothed slow rate from labels
    known strictly before that Create. Returned in the order of `queries`."""
    known = labels.sort_values("known_ts", kind="stable").reset_index(drop=True)
    known["known_ts"] = known["known_ts"].astype(TIMESTAMP_DTYPE)
    grouped = known.groupby("vendor", sort=False)
    known["seen"] = grouped.cumcount() + 1
    known["slow_seen"] = grouped["label"].cumsum()
    ordered = queries.reset_index(drop=True).assign(row=lambda q: np.arange(len(q)))
    ordered["create_ts"] = ordered["create_ts"].astype(TIMESTAMP_DTYPE)
    ordered = ordered.sort_values("create_ts", kind="stable")
    merged = pd.merge_asof(
        ordered,
        known[["vendor", "known_ts", "seen", "slow_seen"]],
        left_on="create_ts",
        right_on="known_ts",
        by="vendor",
        allow_exact_matches=False,
        direction="backward",
    )
    seen = merged["seen"].fillna(0.0).to_numpy(dtype=float)
    slow_seen = merged["slow_seen"].fillna(0.0).to_numpy(dtype=float)
    rate = pd.Series((slow_seen + smoothing * prior) / (seen + smoothing), index=merged["row"])
    return rate.sort_index().reset_index(drop=True)


@dataclass(frozen=True)
class FoldData:
    fold: int
    cutoff: pd.Timestamp
    train: pd.DataFrame
    valid: pd.DataFrame
    features: list[str]
    thresholds: pd.DataFrame


def split_fold(
    as_of_cutoff: pd.DataFrame, as_of_t: pd.DataFrame, cutoff: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train = 3-way items as of the fold cutoff; validation = 3-way items as of T whose PO's
    first item was created on or after the cutoff (a PO stays in one set, B9 3.7)."""
    train = as_of_cutoff.loc[as_of_cutoff["item_category"].isin(THREE_WAY)]
    in_valid = as_of_t["item_category"].isin(THREE_WAY) & (as_of_t["po_first_create_ts"] >= cutoff)
    return train.reset_index(drop=True), as_of_t.loc[in_valid].reset_index(drop=True)


def add_features(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    attributes: pd.DataFrame,
    labels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Join the L0 attributes, add the vendor rate and spend-area dummies (top-k from train).

    All three features are taken at Create and reused at L1/L2: less information than the
    landmark allows, never more.
    """
    train = train.merge(attributes, on="case_id", how="left", validate="one_to_one")
    valid = valid.merge(attributes, on="case_id", how="left", validate="one_to_one")
    labels = labels.merge(attributes[["case_id", "vendor"]], on="case_id", how="inner")
    for frame in (train, valid):
        frame["vendor_slow_rate"] = vendor_slow_rate(
            frame[["vendor", "create_ts"]], labels, VENDOR_SMOOTHING, SLOW_PRIOR
        ).to_numpy()
    # the most common area is the reference level (no dummy)
    top = train["spend_area"].value_counts().index[:SPEND_TOP_K].tolist()
    dummies = [f"spend: {area}" for area in top[1:]]
    for frame in (train, valid):
        for area, column in zip(top[1:], dummies, strict=True):
            frame[column] = (frame["spend_area"] == area).astype(float)
    return train, valid, [*FEATURE_BASE, *dummies]


def landmark_rows(frame: pd.DataFrame, landmark: str) -> pd.DataFrame:
    """The landmark set with `t` = days from the landmark to payment or censoring."""
    if landmark == "L0":
        rows = frame.copy()
        rows["t"] = rows["time"]
    elif landmark in ("L1", "L2"):
        start = "l1_days" if landmark == "L1" else "l2_days"
        rows = frame.loc[frame[f"in_{landmark}"]].copy()
        rows["t"] = rows["time"] - rows[start]
    else:
        msg = f"unknown landmark {landmark!r}"
        raise ValueError(msg)
    return rows.reset_index(drop=True)


def step_median(times: FloatArray, survival: FloatArray) -> float:
    """First time S(t) <= 0.5; if the curve stops above 0.5, extend the line from (0, 1)
    through the last point (same extrapolation as SurvivalEVAL)."""
    reached = np.flatnonzero(survival <= 0.5)
    if len(reached) > 0:
        return float(times[reached[0]])
    lowest = float(survival[-1])
    if lowest >= 1.0:
        return float("inf")
    return 0.5 * float(times[-1]) / (1.0 - lowest)


def cox_medians(baseline: StepCurve, log_hazard: FloatArray) -> FloatArray:
    """Median of S(t|x) = exp(-H0(t) exp(lp)) per row: first t with H0(t) >= ln 2 / exp(lp)."""
    hazard_ratio = np.exp(log_hazard)
    needed = np.log(2.0) / hazard_ratio
    index = np.searchsorted(baseline.heights, needed, side="left")
    reached = index < len(baseline.heights)
    medians = np.empty(len(log_hazard))
    medians[reached] = baseline.times[index[reached]]
    lowest = np.exp(-baseline.heights[-1] * hazard_ratio[~reached])
    medians[~reached] = 0.5 * baseline.times[-1] / np.maximum(1.0 - lowest, 1e-12)
    return medians


@dataclass(frozen=True)
class Predictions:
    risk: FloatArray  # P(paid by tau): higher = paid sooner (Uno's C convention)
    median: FloatArray  # point prediction for MAE-PO


def km_predictions(train: pd.DataFrame, valid: pd.DataFrame) -> Predictions:
    risk = np.full(len(valid), np.nan)
    median = np.full(len(valid), np.nan)
    for category, rows in train.groupby("item_category"):
        curve = km_curve(rows["t"].to_numpy(dtype=float), rows["event"].to_numpy(dtype=bool))
        target = (valid["item_category"] == category).to_numpy()
        risk[target] = 1.0 - float(curve.at(np.array([TAU_DAYS]))[0])
        median[target] = step_median(curve.times, curve.heights)
    return _checked(Predictions(risk, median))


def cox_predictions(
    train: pd.DataFrame, valid: pd.DataFrame, features: list[str]
) -> tuple[Predictions, pd.Series]:
    fit = cox_stratified(train, valid, features, "t", "event", "item_category", COX_PENALIZER)
    risk = np.full(len(valid), np.nan)
    median = np.full(len(valid), np.nan)
    for category, baseline in fit.baseline_cumhaz.items():
        target = (valid["item_category"] == category).to_numpy()
        log_hazard = fit.log_partial_hazard[target]
        at_tau = float(baseline.at(np.array([TAU_DAYS]))[0])
        risk[target] = 1.0 - np.exp(-at_tau * np.exp(log_hazard))
        median[target] = cox_medians(baseline, log_hazard)
    return _checked(Predictions(risk, median)), fit.coefficients


def _checked(predictions: Predictions) -> Predictions:
    """Every validation item needs a prediction: its category must exist in train."""
    if np.isnan(predictions.risk).any() or np.isnan(predictions.median).any():
        msg = "a validation category has no train rows: no prediction"
        raise ValueError(msg)
    return predictions


def usable_features(train: pd.DataFrame, features: list[str]) -> list[str]:
    """Drop features that are constant in train (Cox cannot fit them).

    Fold 1: 70 days of train follow-up, so Kaplan-Meier reaches no P75, no category gets a
    threshold, no item gets a "slow" label, and every vendor rate equals the prior.
    """
    return [name for name in features if train[name].std() > 0]


def shuffle_outcomes(train: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Permutation check: swap (t, event) pairs between items of the same category."""
    shuffled = train.copy()
    for _, index in train.groupby("item_category").groups.items():
        positions = train.index.get_indexer(index)
        permuted = rng.permutation(positions)
        shuffled.iloc[positions, shuffled.columns.get_loc("t")] = train["t"].to_numpy()[permuted]
        shuffled.iloc[positions, shuffled.columns.get_loc("event")] = train["event"].to_numpy()[
            permuted
        ]
    return shuffled


@dataclass(frozen=True)
class Scorer:
    """Uno's C and MAE-PO for KM and Cox on one validation set, for any bootstrap draw."""

    c_km: UnoConcordance
    c_cox: UnoConcordance
    err_km: FloatArray
    err_cox: FloatArray
    weight: FloatArray

    def score(self, counts: npt.NDArray[np.int64] | None) -> tuple[float, float, float, float]:
        w = self.weight if counts is None else self.weight * counts
        mae_km = float(np.average(self.err_km, weights=w))
        mae_cox = float(np.average(self.err_cox, weights=w))
        return self.c_km.score(counts), self.c_cox.score(counts), mae_km, mae_cox


@dataclass(frozen=True)
class Reference:
    """What both models are scored against: model-free, built once per validation set."""

    t: FloatArray
    event: npt.NDArray[np.bool_]
    ipcw: FloatArray  # 1 / G(t) for t < tau, else 0
    surrogate: FloatArray  # MAE-PO: event time, or pseudo-observation when censored
    weight: FloatArray


def make_reference(train: pd.DataFrame, valid: pd.DataFrame) -> Reference:
    t = valid["t"].to_numpy(dtype=float)
    event = valid["event"].to_numpy(dtype=bool)
    train_t = train["t"].to_numpy(dtype=float)
    train_event = train["event"].to_numpy(dtype=bool)
    ipcw = np.zeros(len(valid))
    early = t < TAU_DAYS
    # Uno's C needs the censoring of the set being scored: validation is censored at T (short
    # follow-up), train at the fold cutoff, so G comes from validation, not from train
    ipcw[early] = inverse_censoring_weights(t, event, t[early])
    surrogate, weight = mae_po_surrogates(t, event, train_t, train_event)
    return Reference(t, event, ipcw, surrogate, weight)


def make_scorer(
    ref: Reference, km: Predictions, cox: Predictions, horizon: float | None = MAE_HORIZON
) -> Scorer:
    """`horizon` clips surrogates and predictions (SurvivalEVAL `truncated_time`);
    None = unclipped, the first-run reading."""
    cap = np.inf if horizon is None else horizon
    surrogate = np.minimum(ref.surrogate, cap)
    return Scorer(
        UnoConcordance(ref.t, ref.event, km.risk, ref.ipcw, TAU_DAYS),
        UnoConcordance(ref.t, ref.event, cox.risk, ref.ipcw, TAU_DAYS),
        np.abs(surrogate - np.minimum(km.median, cap)),
        np.abs(surrogate - np.minimum(cox.median, cap)),
        ref.weight,
    )


def gains(c_km: float, c_cox: float, mae_km: float, mae_cox: float) -> tuple[float, float]:
    """(C gain, relative MAE gain) of Cox over KM."""
    return c_cox - c_km, (mae_km - mae_cox) / mae_km


def permutation_p_value(observed: float, null: FloatArray) -> float:
    """One-sided permutation p-value with the observed value counted as one draw."""
    return float((1 + np.sum(null >= observed)) / (1 + len(null)))


def po_bootstrap_counts(
    po: pd.Series, n_draws: int, rng: np.random.Generator
) -> list[npt.NDArray[np.int64]]:
    """Per-item counts for `n_draws` resamples of whole POs (items of a PO move together)."""
    codes, uniques = pd.factorize(po)
    n_po = len(uniques)
    draws: list[npt.NDArray[np.int64]] = []
    for _ in range(n_draws):
        per_po = np.bincount(rng.integers(0, n_po, n_po), minlength=n_po).astype(np.int64)
        draws.append(per_po[codes])
    return draws


# Deciding columns first (C1); the rest explain the result and do not change the verdict.
RESULT_COLUMNS = [
    "fold",
    "landmark",
    "n_train",
    "n_valid",
    "n_valid_paid",
    "c_km",
    "c_cox",
    "c_gain",
    "c_gain_lo",
    "c_gain_hi",
    "mae_km",
    "mae_cox",
    "mae_gain",
    "mae_gain_lo",
    "mae_gain_hi",
    "leak_alarm",
    "permutation_ok",
    "passes",
    "perm_p_c",
    "perm_p_mae",
    "perm_c_gain_mean",
    "perm_c_gain_max",
    "perm_mae_gain_mean",
    "perm_mae_gain_max",
    "perm_max_abs_coef",
    "max_abs_coef",
    "dropped_features",
    "share_censored",
    "share_cox_median_beyond_train",
    "mae_paid_km",
    "mae_paid_cox",
    "mae_gain_unclipped",
]


def leak_alarm(c_cox: float, mae_gain: float) -> bool:
    """C1: results this good suggest leakage -> stop and investigate."""
    return bool(c_cox > LEAK_C or mae_gain > LEAK_MAE_GAIN)


def passes_rule(
    c_gain: float,
    c_lower: float,
    mae_gain: float,
    mae_lower: float,
    permutation_ok: bool,
    leak: bool,
) -> bool:
    """C1 for one fold x landmark: both gains big enough, both CIs above 0, the permuted
    refit loses the gain, and no leakage alarm."""
    return bool(
        c_gain >= C_GAIN_MIN
        and mae_gain >= MAE_GAIN_MIN
        and c_lower > 0
        and mae_lower > 0
        and permutation_ok
        and not leak
    )


def evaluate_landmark(
    data: FoldData,
    landmark: str,
    rng: np.random.Generator,
    n_bootstrap: int,
    n_permutations: int = N_PERMUTATIONS,
) -> tuple[dict[str, object], pd.Series]:
    train = landmark_rows(data.train, landmark)
    valid = landmark_rows(data.valid, landmark)
    check_landmark_follow_up(train, valid, landmark)
    features = usable_features(train, data.features)
    km = km_predictions(train, valid)
    cox, coefficients = cox_predictions(train, valid, features)
    ref = make_reference(train, valid)
    scorer = make_scorer(ref, km, cox)
    c_km, c_cox, mae_km, mae_cox = scorer.score(None)
    c_gain, mae_gain = gains(c_km, c_cox, mae_km, mae_cox)

    boot = np.array(
        [
            gains(*scorer.score(counts))
            for counts in po_bootstrap_counts(valid["purchasing_document"], n_bootstrap, rng)
        ]
    )
    c_lo, c_hi = np.quantile(boot[:, 0], [0.025, 0.975])
    mae_lo, mae_hi = np.quantile(boot[:, 1], [0.025, 0.975])

    perm_gains: list[tuple[float, float]] = []
    perm_max_coef = 0.0
    for _ in range(n_permutations):
        permuted, perm_coefficients = cox_predictions(shuffle_outcomes(train, rng), valid, features)
        perm_gains.append(gains(*make_scorer(ref, km, permuted).score(None)))
        perm_max_coef = max(perm_max_coef, float(perm_coefficients.abs().max()))
    null = np.array(perm_gains)
    p_c = permutation_p_value(c_gain, null[:, 0])
    p_mae = permutation_p_value(mae_gain, null[:, 1])
    _, unclipped_mae_gain = gains(*make_scorer(ref, km, cox, horizon=None).score(None))

    leak = leak_alarm(c_cox, mae_gain)
    permutation_ok = p_c <= PERMUTATION_ALPHA and p_mae <= PERMUTATION_ALPHA
    passes = passes_rule(c_gain, float(c_lo), mae_gain, float(mae_lo), permutation_ok, leak)
    paid = ref.event
    row: dict[str, object] = {
        "fold": data.fold,
        "landmark": landmark,
        "n_train": len(train),
        "n_valid": len(valid),
        "n_valid_paid": int(paid.sum()),
        "c_km": c_km,
        "c_cox": c_cox,
        "c_gain": c_gain,
        "c_gain_lo": float(c_lo),
        "c_gain_hi": float(c_hi),
        "mae_km": mae_km,
        "mae_cox": mae_cox,
        "mae_gain": mae_gain,
        "mae_gain_lo": float(mae_lo),
        "mae_gain_hi": float(mae_hi),
        "leak_alarm": leak,
        "permutation_ok": permutation_ok,
        "passes": passes,
        "perm_p_c": p_c,
        "perm_p_mae": p_mae,
        "perm_c_gain_mean": float(null[:, 0].mean()),
        "perm_c_gain_max": float(null[:, 0].max()),
        "perm_mae_gain_mean": float(null[:, 1].mean()),
        "perm_mae_gain_max": float(null[:, 1].max()),
        "perm_max_abs_coef": perm_max_coef,
        "max_abs_coef": float(coefficients.abs().max()),
        "dropped_features": ", ".join(sorted(set(data.features) - set(features))),
        "share_censored": float(1.0 - paid.mean()),
        "share_cox_median_beyond_train": float((cox.median > train["t"].max()).mean()),
        "mae_paid_km": float(np.abs(ref.t[paid] - km.median[paid]).mean()),
        "mae_paid_cox": float(np.abs(ref.t[paid] - cox.median[paid]).mean()),
        "mae_gain_unclipped": unclipped_mae_gain,
    }
    return row, coefficients


def build_fold(
    events: pd.DataFrame,
    fold: int,
    attributes: pd.DataFrame,
    as_of_t: pd.DataFrame,
) -> FoldData:
    """Train/validation frames with features for one fold; `events` must end before T."""
    cutoff = FOLD_CUTOFFS[fold]
    thresholds, _ = learn_thresholds(events, cutoff)  # P75 relearned on the fold's train (B4)
    labels = slow_labels(events, thresholds)
    train, valid = split_fold(outcomes_as_of(events, cutoff), as_of_t, cutoff)
    train, valid, features = add_features(train, valid, attributes, labels)
    return FoldData(fold, cutoff, train, valid, features, thresholds)


def check_landmark_follow_up(train: pd.DataFrame, valid: pd.DataFrame, landmark: str) -> None:
    """C1: tau must lie inside the observed follow-up of each category, in train and validation."""
    for name, frame in (("train", train), ("validation", valid)):
        longest = frame.groupby("item_category")["t"].max()
        short = longest.loc[longest < TAU_DAYS]
        if len(short) > 0:
            msg = f"{landmark} {name}: follow-up shorter than tau for {short.round(1).to_dict()}"
            raise ValueError(msg)


def check_follow_up() -> None:
    """C1: tau must fit inside the follow-up of every fold's train and validation."""
    for fold, cutoff in FOLD_CUTOFFS.items():
        train_days = (cutoff - LOG_START) / pd.Timedelta(days=1)
        valid_days = (SPLIT_CUTOFF - cutoff) / pd.Timedelta(days=1)
        if min(train_days, valid_days) < TAU_DAYS:
            msg = f"fold {fold}: follow-up {train_days:.0f}/{valid_days:.0f} days < tau"
            raise ValueError(msg)


def run_signal_check(
    events: pd.DataFrame, n_bootstrap: int = N_BOOTSTRAP
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per fold x landmark, Cox coefficients) on data before T only."""
    check_follow_up()
    events = events_before_split(events)
    attributes = case_attributes(events)
    as_of_t = outcomes_as_of(events, SPLIT_CUTOFF)
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, object]] = []
    coefficients: list[pd.DataFrame] = []
    for fold in FOLD_CUTOFFS:
        data = build_fold(events, fold, attributes, as_of_t)
        for landmark in LANDMARKS:
            row, coef = evaluate_landmark(data, landmark, rng, n_bootstrap)
            rows.append(row)
            coefficients.append(
                pd.DataFrame(
                    {"fold": fold, "landmark": landmark, "feature": coef.index, "coef": coef}
                )
            )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS), pd.concat(coefficients, ignore_index=True)


def permutation_sensitivity(
    events: pd.DataFrame,
    fold: int,
    landmark: str,
    n_permutations: int = SENSITIVITY_PERMUTATIONS,
) -> dict[str, object]:
    """One fold x landmark again with more null refits, to see how precise p is.

    Report only: the verdict is the locked N_PERMUTATIONS run. With B refits p cannot go below
    1 / (1 + B), so 19 refits can only say "p <= 0.05", not how far below.
    """
    check_follow_up()
    events = events_before_split(events)
    data = build_fold(events, fold, case_attributes(events), outcomes_as_of(events, SPLIT_CUTOFF))
    rng = np.random.default_rng(SEED + fold)
    row, _ = evaluate_landmark(data, landmark, rng, N_BOOTSTRAP, n_permutations)
    return row


def verdict(results: pd.DataFrame) -> dict[str, str]:
    """Per landmark: "stop" if any fold raised the leakage alarm (C1: investigate first),
    else "pass" when it passes in every deciding fold, else "fail"."""
    status: dict[str, str] = {}
    for landmark, group in results.groupby("landmark", sort=True):
        if group["leak_alarm"].any():
            status[str(landmark)] = "stop"
            continue
        deciding = group.loc[group["fold"].isin(DECIDING_FOLDS)]
        ok = len(deciding) == len(DECIDING_FOLDS) and bool(deciding["passes"].all())
        status[str(landmark)] = "pass" if ok else "fail"
    return status


def variance_explained(as_of_t: pd.DataFrame, attributes: pd.DataFrame) -> pd.DataFrame:
    """PLAN signal check 1: share of variance in log(1 + days to first payment) per factor.

    Paid payment-model items before T. eta^2 = between-group / total sum of squares;
    epsilon^2 corrects for the number of groups (vendor has ~1,900, so eta^2 alone flatters it).
    """
    paid = as_of_t.loc[as_of_t["event"]].merge(attributes, on="case_id", how="left")
    y = np.log1p(paid["time"].to_numpy(dtype=float))
    total = float(((y - y.mean()) ** 2).sum())
    n = len(y)
    rows: list[dict[str, object]] = []
    for factor in ("item_category", "vendor", "document_type", "spend_area"):
        groups = paid[factor].astype(str).to_numpy()
        frame = pd.DataFrame({"g": groups, "y": y})
        stats = frame.groupby("g")["y"].agg(["mean", "count"])
        between = float((stats["count"] * (stats["mean"] - y.mean()) ** 2).sum())
        k = len(stats)
        within_ms = (total - between) / max(n - k, 1)
        rows.append(
            {
                "factor": factor,
                "levels": k,
                "eta_sq": between / total,
                "epsilon_sq": (between - (k - 1) * within_ms) / total,
            }
        )
    return pd.DataFrame(rows)


def thursday_share(events: pd.DataFrame) -> float:
    """PLAN signal check 6: share of payment CIs before T on a Thursday (Europe/Amsterdam)."""
    with duckdb.connect() as con:
        build_cases_as_of(con, events, SPLIT_CUTOFF)
        row = con.execute(
            """
            SELECT AVG(
                CASE WHEN DAYOFWEEK(TIMEZONE('Europe/Amsterdam', event_ts)) = 4 THEN 1 ELSE 0 END
            )
            FROM core_events
            WHERE is_payment
            """
        ).fetchone()
    if row is None:
        msg = "no payment CIs before T"
        raise ValueError(msg)
    return float(row[0])
