"""Landmark models (PLAN "DS", decision log C2, C4, C6, B10): Kaplan-Meier vs Cox vs AFT.

- One model per landmark (L0 Create, L1 first GR, L2 first IR), 3-way categories only (C2);
  2-way keeps Kaplan-Meier.
- KM = one curve per category. Cox = one baseline per category (strata) on the Fine-Gray
  time of B3, i.e. a Fine-Gray model. AFT = Weibull / log-normal / log-logistic, family by
  AIC on train, category as a covariate (C4).
- Features: p2p.ml.features (C3/C5) + the vendor's time-aware slow rate known at Create
  (signal check), encoded with levels learned on train only.
- Selection (C6): start from KM; a more complex model replaces the current one only when the
  95% PO-bootstrap CI of both gains (Uno's C and MAE-PO clipped at day 90) is above 0 in
  folds 2 and 3. Order km -> cox -> aft (C4: the simpler model wins a tie).
- Folds use tau = 60 (C1: fold 3 follows up 76 days). The main test (train before T, test =
  POs created from T, followed to the log's end) uses tau = 90 and AUC/Brier at 30/60/90 (B4).
- B10: the models answer P(paid within 30/60/90 days); medians are clipped at 90 for MAE.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ml import features as ft
from p2p.ml.concordance import UnoConcordance
from p2p.ml.signal_check import (
    COX_PENALIZER,
    FOLD_CUTOFFS,
    LEAK_C,
    LEAK_MAE_GAIN,
    MAE_HORIZON,
    SEED,
    SLOW_PRIOR,
    THREE_WAY,
    VENDOR_SMOOTHING,
    cox_medians,
    events_before_split,
    landmark_rows,
    outcomes_as_of,
    outcomes_full_log,
    po_bootstrap_counts,
    slow_labels,
    split_fold,
    step_median,
    vendor_slow_rate,
)
from p2p.ml.survival_adapters import (
    aft_best,
    auc_and_brier,
    cox_stratified,
    inverse_censoring_weights,
    km_curve,
    mae_po_surrogates,
    xgbse_debiased_bce,
)
from p2p.ml.thresholds import learn_thresholds
from p2p.transform.cases import SPLIT_CUTOFF

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

HORIZONS = np.array([30.0, 60.0, 90.0])  # B10: the only times the models answer
FOLD_TAU = 60.0  # C1 / C6
TEST_TAU = 90.0  # B4 rev. 1.1: preferred; usable_tau may fall back
# E2 rev. 2026-12-15 (audit round 3, M1): a horizon is scored only while the scored set's
# censoring survival G(h) >= 0.2, i.e. no IPCW weight above 5. Past that a few hundred late
# items carry Uno's C, AUC and Brier (L1 day 90: 441 of 40,754 at risk, 1/G = 28.5). sksurv's
# guide: keep P(censored after tau) clearly above 0, conservatively near the 80th percentile.
MIN_CENSORING_SURVIVAL = 0.2
SELECTION_FOLDS = (2, 3)  # C6: a model must win in both
CANDIDATES = ("km", "cox", "aft", "xgbse")  # simplest first (C4)
PAIRS = tuple(
    (base, candidate) for i, base in enumerate(CANDIDATES) for candidate in CANDIDATES[i + 1 :]
)
N_BOOTSTRAP = 200
WITHIN_DAYS = 7.0  # PLAN headline metric "% within +-7 days"
MAX_DUMMIES = 10  # per categorical column, as in the signal check's spend-area top-k
MIN_LEVEL_SHARE = 0.01  # a level in < 1% of train rows joins the reference (as C5 for activities)
AFT_PENALIZER = 0.01
AFTER_GR = "3-way match, invoice after GR"
COUNT_FEATURES = ("quantity_changes", "price_changes")  # log1p: a few items have dozens
ID_COLUMNS = ["case_id", "purchasing_document", "item_category", "t", "event"]


# --- encoding (levels from train only) ------------------------------------------------------


@dataclass(frozen=True)
class EncodedColumn:
    name: str
    source: str  # the raw feature it comes from (checked against the C3/C5 allowlist)
    kind: str  # "value" | "log1p" | "dummy"
    level: str = ""


@dataclass(frozen=True)
class Encoder:
    landmark: str
    columns: list[EncodedColumn]

    @property
    def names(self) -> list[str]:
        return [column.name for column in self.columns]


def dummy_levels(values: pd.Series) -> list[str]:
    """Levels that get a dummy: the most common is the reference; rare levels join it."""
    share = values.astype(str).value_counts(normalize=True, sort=True)
    frequent = [str(level) for level in share.index[share.to_numpy() >= MIN_LEVEL_SHARE]]
    return frequent[1 : MAX_DUMMIES + 1]


def _apply(column: EncodedColumn, frame: pd.DataFrame) -> pd.Series:
    raw = frame["vendor_slow_rate"] if column.name == "vendor_slow_rate" else frame[column.source]
    if column.kind == "dummy":
        return (raw.astype(str) == column.level).astype(float)
    if column.kind == "log1p":
        return pd.Series(np.log1p(raw.to_numpy(dtype=float)), index=raw.index)
    return raw.astype(float)


def fit_encoder(train: pd.DataFrame, landmark: str) -> Encoder:
    """Encoded columns for `landmark`, learned from the train rows; constant ones dropped."""
    categorical = ["spend_area", "document_type", "company"]
    if landmark == "L2":
        categorical.append("ir_weekday")
    candidates = [
        EncodedColumn("vendor_slow_rate", "vendor", "value"),
        EncodedColumn("log_value", "log_value", "value"),
        EncodedColumn("log_po_items", "po_items", "log1p"),
    ]
    for name in ft.frequent_activity_features(train, landmark):
        kind = "log1p" if name in COUNT_FEATURES else "value"
        candidates.append(EncodedColumn(f"log_{name}" if kind == "log1p" else name, name, kind))
    if landmark in ("L1", "L2"):
        candidates.append(EncodedColumn("gr_lag_vs_vendor", "gr_lag_vs_vendor", "value"))
    if landmark == "L2":
        candidates.append(EncodedColumn("ir_before_gr", "ir_before_gr", "value"))
    for source in categorical:
        for level in dummy_levels(train[source]):
            candidates.append(EncodedColumn(f"{source}={level}", source, "dummy", level))
    ft.check_allowed(sorted({column.source for column in candidates}), landmark)
    kept = [column for column in candidates if float(_apply(column, train).std()) > 0]
    return Encoder(landmark, kept)


def encode(encoder: Encoder, frame: pd.DataFrame) -> pd.DataFrame:
    """ID columns + the encoded features, in the encoder's order."""
    encoded = pd.DataFrame(
        {column.name: _apply(column, frame).to_numpy() for column in encoder.columns},
        index=frame.index,
    )
    return pd.concat([frame[ID_COLUMNS], encoded], axis=1)


# --- data for one landmark -------------------------------------------------------------------


@dataclass(frozen=True)
class LandmarkData:
    landmark: str
    train: pd.DataFrame
    evaluate: pd.DataFrame
    encoder: Encoder


def vendor_labels(events: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Slow labels with the item's vendor, the input of vendor_slow_rate."""
    vendors = events[["case_id", "vendor"]].drop_duplicates("case_id")
    return labels.merge(vendors, on="case_id", how="inner", validate="one_to_one")


def with_raw_features(
    outcomes: pd.DataFrame,
    events: pd.DataFrame,
    landmark: str,
    gr_prior: float,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    """The landmark set of `outcomes` with its raw features from `events` (same cutoff)."""
    rows = landmark_rows(outcomes, landmark)
    raw = ft.landmark_features(events, landmark, gr_prior).drop(columns="item_category")
    merged = rows.merge(raw, on="case_id", how="left", validate="one_to_one")
    if merged["vendor"].isna().any():
        msg = f"{landmark}: landmark rows without a landmark event in the events given"
        raise ValueError(msg)
    queries = merged[["vendor", "create_ts"]]
    merged["vendor_slow_rate"] = vendor_slow_rate(
        queries, labels, VENDOR_SMOOTHING, SLOW_PRIOR
    ).to_numpy()
    return merged


def build_landmark_data(
    train_events: pd.DataFrame,
    train_outcomes: pd.DataFrame,
    eval_events: pd.DataFrame,
    eval_outcomes: pd.DataFrame,
    labels: pd.DataFrame,
    landmark: str,
) -> LandmarkData:
    """`train_events` must stop at the train cutoff: the GR-lag prior and every train feature
    come from them. Evaluation features may use evaluation events up to each landmark."""
    gr_prior = ft.gr_lag_prior(train_events)
    train = with_raw_features(train_outcomes, train_events, landmark, gr_prior, labels)
    evaluate = with_raw_features(eval_outcomes, eval_events, landmark, gr_prior, labels)
    encoder = fit_encoder(train, landmark)
    return LandmarkData(landmark, encode(encoder, train), encode(encoder, evaluate), encoder)


# --- predictions -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SurvivalPrediction:
    """p_paid[:, k] = P(paid within HORIZONS[k] days of the landmark); median for MAE-PO."""

    p_paid: FloatArray
    median: FloatArray

    def risk(self, tau: float) -> FloatArray:
        """Uno's C score: higher = paid sooner."""
        return self.p_paid[:, int(np.flatnonzero(tau == HORIZONS)[0])]


def _checked(prediction: SurvivalPrediction) -> SurvivalPrediction:
    if np.isnan(prediction.p_paid).any() or np.isnan(prediction.median).any():
        msg = "missing prediction: an evaluation category has no train rows"
        raise ValueError(msg)
    return prediction


def km_predict(train: pd.DataFrame, evaluate: pd.DataFrame) -> SurvivalPrediction:
    p_paid = np.full((len(evaluate), len(HORIZONS)), np.nan)
    median = np.full(len(evaluate), np.nan)
    for category, rows in train.groupby("item_category"):
        curve = km_curve(rows["t"].to_numpy(dtype=float), rows["event"].to_numpy(dtype=bool))
        target = (evaluate["item_category"] == category).to_numpy()
        p_paid[target] = 1.0 - curve.at(HORIZONS)
        median[target] = step_median(curve.times, curve.heights)
    return _checked(SurvivalPrediction(p_paid, median))


def cox_predict(
    train: pd.DataFrame, evaluate: pd.DataFrame, features: list[str]
) -> tuple[SurvivalPrediction, pd.Series]:
    fit = cox_stratified(train, evaluate, features, "t", "event", "item_category", COX_PENALIZER)
    p_paid = np.full((len(evaluate), len(HORIZONS)), np.nan)
    median = np.full(len(evaluate), np.nan)
    for category, baseline in fit.baseline_cumhaz.items():
        target = (evaluate["item_category"] == category).to_numpy()
        ratio = np.exp(fit.log_partial_hazard[target])
        p_paid[target] = 1.0 - np.exp(-np.outer(ratio, baseline.at(HORIZONS)))
        median[target] = cox_medians(baseline, fit.log_partial_hazard[target])
    return _checked(SurvivalPrediction(p_paid, median)), fit.coefficients


def with_category_flag(frame: pd.DataFrame) -> pd.DataFrame:
    """AFT and xgbse have no strata: the 3-way category enters as a 0/1 covariate."""
    return frame.assign(is_after_gr=(frame["item_category"] == AFTER_GR).astype(float))


@dataclass(frozen=True)
class AftInfo:
    family: str
    aic: dict[str, float]
    coefficients: pd.Series


def aft_predict(
    train: pd.DataFrame, evaluate: pd.DataFrame, features: list[str]
) -> tuple[SurvivalPrediction, AftInfo]:
    """AFT has no strata: the category enters as a covariate."""
    columns = [*features, "is_after_gr"]
    train, evaluate = with_category_flag(train), with_category_flag(evaluate)
    fit = aft_best(train, evaluate, columns, "t", "event", HORIZONS, AFT_PENALIZER)
    prediction = SurvivalPrediction(fit.p_paid, fit.median)
    return _checked(prediction), AftInfo(fit.family, fit.aic, fit.coefficients)


def grid_median(times: FloatArray, survival: FloatArray) -> FloatArray:
    """Per row: first grid time with S <= 0.5; if the row never gets there, the line from
    (0, 1) through its last point, as step_median does for one curve."""
    reached = survival <= 0.5
    first = times[reached.argmax(axis=1)]
    lowest = survival[:, -1]
    extended = np.where(lowest < 1.0, 0.5 * times[-1] / np.maximum(1.0 - lowest, 1e-12), np.inf)
    return np.where(reached.any(axis=1), first, extended)


def xgbse_predict(
    train: pd.DataFrame, evaluate: pd.DataFrame, features: list[str]
) -> SurvivalPrediction:
    """xgbse DebiasedBCE (C4 challenger, default parameters); category as a covariate.
    Past its last bin the curve stays flat (bins end at the train's 99th event percentile)."""
    columns = [*features, "is_after_gr"]
    train, evaluate = with_category_flag(train), with_category_flag(evaluate)
    grid = xgbse_debiased_bce(train, evaluate, columns, "t", "event")
    p_paid = np.column_stack(
        [1.0 - grid.at(np.full(len(evaluate), horizon)) for horizon in HORIZONS]
    )
    return _checked(SurvivalPrediction(p_paid, grid_median(grid.times, grid.survival)))


@dataclass(frozen=True)
class Fitted:
    predictions: dict[str, SurvivalPrediction]
    cox_coefficients: pd.Series
    aft: AftInfo


def fit_all(data: LandmarkData) -> Fitted:
    for frame in (data.train, data.evaluate):
        if not frame["item_category"].isin(THREE_WAY).all():
            msg = "C2: Cox/AFT are 3-way only; 2-way and consignment keep Kaplan-Meier"
            raise ValueError(msg)
    features = data.encoder.names
    km = km_predict(data.train, data.evaluate)
    cox, cox_coefficients = cox_predict(data.train, data.evaluate, features)
    aft, aft_info = aft_predict(data.train, data.evaluate, features)
    xgbse = xgbse_predict(data.train, data.evaluate, features)
    predictions = {"km": km, "cox": cox, "aft": aft, "xgbse": xgbse}
    return Fitted(predictions, cox_coefficients, aft_info)


# --- scoring ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reference:
    """What every model is scored against: model-free, one per evaluation set."""

    t: FloatArray
    event: npt.NDArray[np.bool_]
    ipcw: FloatArray  # 1 / G(t) for t < tau, else 0
    surrogate: FloatArray  # MAE-PO surrogate, clipped at MAE_HORIZON (B10, C1)
    weight: FloatArray
    tau: float


def check_follow_up(train: pd.DataFrame, evaluate: pd.DataFrame, tau: float) -> None:
    """Uno's C needs tau inside the observed follow-up of every category in both sets."""
    for name, frame in (("train", train), ("evaluation", evaluate)):
        longest = frame.groupby("item_category")["t"].max()
        short = longest.loc[longest < tau]
        if len(short) > 0:
            msg = f"{name}: follow-up shorter than tau = {tau} for {short.round(1).to_dict()}"
            raise ValueError(msg)


def censoring_survival(frame: pd.DataFrame, horizon: float) -> float:
    """G(horizon): Kaplan-Meier of the censoring times of `frame` (0 when it reaches 0)."""
    t = frame["t"].to_numpy(dtype=float)
    event = frame["event"].to_numpy(dtype=bool)
    try:
        weight = float(inverse_censoring_weights(t, event, np.array([horizon]))[0])
    except ValueError:  # sksurv refuses a censoring survival of 0
        return 0.0
    return 1.0 / weight if np.isfinite(weight) and weight > 0 else 0.0


def scorable(frame: pd.DataFrame, horizon: float) -> bool:
    """E2 rev.: every category followed past `horizon` and G(horizon) >= the minimum."""
    followed = float(frame.groupby("item_category")["t"].max().min()) >= horizon
    return followed and censoring_survival(frame, horizon) >= MIN_CENSORING_SURVIVAL


def usable_tau(train: pd.DataFrame, evaluate: pd.DataFrame, preferred: float) -> float:
    """`preferred` if every category of both sets is followed that long and the scored set
    still has G(tau) >= MIN_CENSORING_SURVIVAL, else the largest horizon that does (L1/L2
    start later, so their test follow-up is shorter than L0's)."""
    shortest = min(
        float(frame.groupby("item_category")["t"].max().min()) for frame in (train, evaluate)
    )
    fitting = [float(h) for h in HORIZONS if h <= min(preferred, shortest)]
    if len(fitting) == 0:
        msg = f"follow-up {shortest:.1f} days is shorter than every horizon {HORIZONS.tolist()}"
        raise ValueError(msg)
    weighted = [h for h in fitting if censoring_survival(evaluate, h) >= MIN_CENSORING_SURVIVAL]
    if len(weighted) == 0:
        msg = f"censoring survival below {MIN_CENSORING_SURVIVAL} at every horizon {fitting}"
        raise ValueError(msg)
    return max(weighted)


def make_reference(train: pd.DataFrame, evaluate: pd.DataFrame, tau: float) -> Reference:
    check_follow_up(train, evaluate, tau)
    t = evaluate["t"].to_numpy(dtype=float)
    event = evaluate["event"].to_numpy(dtype=bool)
    ipcw = np.zeros(len(evaluate))
    early = t < tau
    # censoring of the set being scored (evaluation is censored at its own cutoff)
    ipcw[early] = inverse_censoring_weights(t, event, t[early])
    surrogate, weight = mae_po_surrogates(
        t, event, train["t"].to_numpy(dtype=float), train["event"].to_numpy(dtype=bool)
    )
    return Reference(t, event, ipcw, np.minimum(surrogate, MAE_HORIZON), weight, tau)


@dataclass(frozen=True)
class ModelScorer:
    """Uno's C and MAE-PO of one model, for the full set or any bootstrap draw."""

    concordance: UnoConcordance
    error: FloatArray
    weight: FloatArray

    def score(self, counts: IntArray | None) -> tuple[float, float]:
        w = self.weight if counts is None else self.weight * counts
        return self.concordance.score(counts), float(np.average(self.error, weights=w))


def model_scorer(ref: Reference, prediction: SurvivalPrediction) -> ModelScorer:
    error = np.abs(ref.surrogate - np.minimum(prediction.median, MAE_HORIZON))
    concordance = UnoConcordance(ref.t, ref.event, prediction.risk(ref.tau), ref.ipcw, ref.tau)
    return ModelScorer(concordance, error, ref.weight)


def leak_alarm(c_index: float, mae_gain_vs_km: float) -> bool:
    """C1: results this good suggest leakage."""
    return bool(c_index > LEAK_C or mae_gain_vs_km > LEAK_MAE_GAIN)


COMPARISON_COLUMNS = [
    "fold",
    "landmark",
    "base",
    "candidate",
    "n_train",
    "n_eval",
    "c_base",
    "c_candidate",
    "c_gain",
    "c_gain_lo",
    "c_gain_hi",
    "mae_base",
    "mae_candidate",
    "mae_gain",
    "mae_gain_lo",
    "mae_gain_hi",
    "leak_alarm",
]


def compare_models(
    ref: Reference,
    predictions: dict[str, SurvivalPrediction],
    draws: list[IntArray],
) -> list[dict[str, object]]:
    """Every PAIRS row: gains of candidate over base with a paired PO-bootstrap 95% CI.

    Relative MAE gain = (MAE base - MAE candidate) / MAE base. The same draws are used for
    every pair, so the CIs of one landmark are comparable.
    """
    scorers = {name: model_scorer(ref, pred) for name, pred in predictions.items()}
    full = {name: scorer.score(None) for name, scorer in scorers.items()}
    boot = {name: np.array([scorer.score(c) for c in draws]) for name, scorer in scorers.items()}
    rows: list[dict[str, object]] = []
    for base, candidate in PAIRS:
        (c_b, mae_b), (c_c, mae_c) = full[base], full[candidate]
        c_gains = boot[candidate][:, 0] - boot[base][:, 0]
        mae_gains = (boot[base][:, 1] - boot[candidate][:, 1]) / boot[base][:, 1]
        c_lo, c_hi = np.quantile(c_gains, [0.025, 0.975])
        mae_lo, mae_hi = np.quantile(mae_gains, [0.025, 0.975])
        mae_vs_km = (full["km"][1] - mae_c) / full["km"][1]
        rows.append(
            {
                "base": base,
                "candidate": candidate,
                "c_base": c_b,
                "c_candidate": c_c,
                "c_gain": c_c - c_b,
                "c_gain_lo": float(c_lo),
                "c_gain_hi": float(c_hi),
                "mae_base": mae_b,
                "mae_candidate": mae_c,
                "mae_gain": (mae_b - mae_c) / mae_b,
                "mae_gain_lo": float(mae_lo),
                "mae_gain_hi": float(mae_hi),
                "leak_alarm": leak_alarm(c_c, mae_vs_km),
            }
        )
    return rows


# --- selection (C6) --------------------------------------------------------------------------


def beats(rows: pd.DataFrame) -> bool:
    """C6: CI lower bounds of both gains > 0 in every selection fold, and no leakage alarm."""
    deciding = rows.loc[rows["fold"].isin(SELECTION_FOLDS)]
    return bool(
        sorted(deciding["fold"].tolist()) == sorted(SELECTION_FOLDS)
        and (deciding["c_gain_lo"] > 0).all()
        and (deciding["mae_gain_lo"] > 0).all()
        and not deciding["leak_alarm"].any()
    )


def choose_model(comparisons: pd.DataFrame) -> str:
    """For one landmark: KM unless a model clearly beats the current choice (C4, C6)."""
    current = CANDIDATES[0]
    for candidate in CANDIDATES[1:]:
        rows = comparisons.loc[
            (comparisons["base"] == current) & (comparisons["candidate"] == candidate)
        ]
        if beats(rows):
            current = candidate
    return current


def select_models(comparisons: pd.DataFrame) -> dict[str, str]:
    return {
        str(landmark): choose_model(group)
        for landmark, group in comparisons.groupby("landmark", sort=True)
    }


# --- runs --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunResult:
    comparisons: pd.DataFrame
    model_info: pd.DataFrame  # AFT family/AIC, feature counts, coefficient tables
    coefficients: pd.DataFrame
    ablations: pd.DataFrame  # Cox without one feature group (C3, D8): report only


def _evaluate_landmark(
    data: LandmarkData, tau: float, rng: np.random.Generator, label: dict[str, object]
) -> tuple[list[dict[str, object]], dict[str, object], pd.DataFrame, Fitted, Reference]:
    fitted = fit_all(data)
    ref = make_reference(data.train, data.evaluate, tau)
    draws = po_bootstrap_counts(data.evaluate["purchasing_document"], N_BOOTSTRAP, rng)
    rows = [
        {**label, "n_train": len(data.train), "n_eval": len(data.evaluate), **row}
        for row in compare_models(ref, fitted.predictions, draws)
    ]
    info: dict[str, object] = {
        **label,
        "n_features": len(data.encoder.names),
        "features": ", ".join(data.encoder.names),
        "aft_family": fitted.aft.family,
        **{f"aic_{family}": value for family, value in fitted.aft.aic.items()},
    }
    coefficients = pd.concat(
        [
            pd.DataFrame(
                {
                    **label,
                    "model": "cox",
                    "term": fitted.cox_coefficients.index,
                    "coef": fitted.cox_coefficients.to_numpy(),
                }
            ),
            pd.DataFrame(
                {
                    **label,
                    "model": f"aft ({fitted.aft.family})",
                    "term": fitted.aft.coefficients.index,
                    "coef": fitted.aft.coefficients.to_numpy(),
                }
            ),
        ],
        ignore_index=True,
    )
    return rows, info, coefficients, fitted, ref


ABLATION_GROUPS: dict[str, tuple[str, ...]] = {
    # C3 / D8 ask for these ablations; the vendor rate is the strongest single feature
    "IR weekday": ("ir_weekday=",),
    "price changes": ("log_price_changes",),
    "vendor slow rate": ("vendor_slow_rate",),
}


def ablation(
    data: LandmarkData, ref: Reference, full: SurvivalPrediction
) -> list[dict[str, object]]:
    """Cox refit without each feature group: how much C and MAE-PO lose (report only)."""
    c_full, mae_full = model_scorer(ref, full).score(None)
    rows: list[dict[str, object]] = []
    for group, prefixes in ABLATION_GROUPS.items():
        kept = [name for name in data.encoder.names if not name.startswith(prefixes)]
        if len(kept) == len(data.encoder.names):
            continue  # the group is not in this landmark's model
        reduced, _ = cox_predict(data.train, data.evaluate, kept)
        c_index, mae = model_scorer(ref, reduced).score(None)
        rows.append(
            {
                "landmark": data.landmark,
                "dropped": group,
                "c_loss": c_full - c_index,
                "mae_loss": (mae - mae_full) / mae_full,
            }
        )
    return rows


def _three_way(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["item_category"].isin(THREE_WAY)].reset_index(drop=True)


def run_folds(events: pd.DataFrame, folds: tuple[int, ...] = SELECTION_FOLDS) -> RunResult:
    """C6 comparisons on the selection folds; uses only events before T."""
    events = events_before_split(events)
    as_of_t = outcomes_as_of(events, SPLIT_CUTOFF)
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, object]] = []
    infos: list[dict[str, object]] = []
    coefficients: list[pd.DataFrame] = []
    ablations: list[dict[str, object]] = []
    for fold in folds:
        cutoff = FOLD_CUTOFFS[fold]
        thresholds, _ = learn_thresholds(events, cutoff)  # P75 relearned on the fold (B4)
        labels = vendor_labels(events, slow_labels(events, thresholds))
        train_out, valid_out = split_fold(outcomes_as_of(events, cutoff), as_of_t, cutoff)
        train_events = events.loc[events["timestamp"] < cutoff].reset_index(drop=True)
        for landmark in ft.LANDMARKS:
            data = build_landmark_data(train_events, train_out, events, valid_out, labels, landmark)
            label: dict[str, object] = {"fold": fold, "landmark": landmark}
            fold_rows, info, coef, fitted, ref = _evaluate_landmark(data, FOLD_TAU, rng, label)
            rows.extend(fold_rows)
            infos.append(info)
            coefficients.append(coef)
            ablations.extend(
                {"fold": fold, **row} for row in ablation(data, ref, fitted.predictions["cox"])
            )
    return RunResult(
        pd.DataFrame(rows, columns=COMPARISON_COLUMNS),
        pd.DataFrame(infos),
        pd.concat(coefficients, ignore_index=True),
        pd.DataFrame(ablations),
    )


TEST_METRIC_COLUMNS = [
    "landmark",
    "model",
    "selected",
    "n_train",
    "n_test",
    "n_test_paid",
    "tau",
    "uno_c",
    "mae_po",
    "within_7_paid",
    "auc_30",
    "auc_60",
    "auc_90",
    "brier_30",
    "brier_60",
    "brier_90",
]


def time_metrics(test: pd.DataFrame, prediction: SurvivalPrediction) -> dict[str, float]:
    """AUC/Brier at each horizon inside the follow-up of every test category and with
    G(h) >= MIN_CENSORING_SURVIVAL (else NaN): a category followed 79 days cannot score day
    90, and neither can a set where only a few hundred items are still followed."""
    test_time = test["t"].to_numpy(dtype=float)
    longest = float(test.groupby("item_category")["t"].max().min())
    usable = np.array(
        [
            longest > h and censoring_survival(test, float(h)) >= MIN_CENSORING_SURVIVAL
            for h in HORIZONS
        ]
    )
    out = {f"{kind}_{int(h)}": float("nan") for kind in ("auc", "brier") for h in HORIZONS}
    metrics = auc_and_brier(
        test_time,
        test["event"].to_numpy(dtype=bool),
        prediction.p_paid[:, usable],
        HORIZONS[usable],
    )
    for h, auc, brier in zip(metrics.times, metrics.auc, metrics.brier, strict=True):
        out[f"auc_{int(h)}"] = float(auc)
        out[f"brier_{int(h)}"] = float(brier)
    return out


def within_days_share(ref: Reference, prediction: SurvivalPrediction) -> float:
    """Paid test items within the 90-day window: share with |median - t| <= 7 days."""
    paid = ref.event & (ref.t <= MAE_HORIZON)
    error = np.abs(np.minimum(prediction.median[paid], MAE_HORIZON) - ref.t[paid])
    return float((error <= WITHIN_DAYS).mean())


@dataclass(frozen=True)
class MainTestResult:
    metrics: pd.DataFrame
    comparisons: pd.DataFrame
    model_info: pd.DataFrame
    coefficients: pd.DataFrame
    predictions: dict[str, Fitted]
    data: dict[str, LandmarkData]


def run_test(events: pd.DataFrame, selected: dict[str, str]) -> MainTestResult:
    """Main test: train = 3-way items created before T as of T; test = POs created from T,
    followed to the log's end. Reported once, after selection (C6 decides, not this)."""
    train_events = events_before_split(events)
    thresholds, _ = learn_thresholds(train_events, SPLIT_CUTOFF)
    # labels known before each test Create; "Vendor creates" dates run past the log (B6)
    system = ~events["activity"].isin(["Vendor creates invoice", "Vendor creates debit memo"])
    data_end = events.loc[system, "timestamp"].max() + pd.Timedelta(seconds=1)
    labels = vendor_labels(events, slow_labels(events, thresholds, as_of=data_end))
    train_out = _three_way(outcomes_as_of(train_events, SPLIT_CUTOFF))
    full = _three_way(outcomes_full_log(events))
    test_out = full.loc[full["po_first_create_ts"] >= SPLIT_CUTOFF].reset_index(drop=True)
    rng = np.random.default_rng(SEED + 100)
    metrics: list[dict[str, object]] = []
    comparisons: list[dict[str, object]] = []
    infos: list[dict[str, object]] = []
    coefficients: list[pd.DataFrame] = []
    fitted_by: dict[str, Fitted] = {}
    data_by: dict[str, LandmarkData] = {}
    for landmark in ft.LANDMARKS:
        data = build_landmark_data(train_events, train_out, events, test_out, labels, landmark)
        tau = usable_tau(data.train, data.evaluate, TEST_TAU)
        label: dict[str, object] = {"fold": "test", "landmark": landmark}
        rows, info, coef, fitted, ref = _evaluate_landmark(data, tau, rng, label)
        comparisons.extend(rows)
        infos.append(info)
        coefficients.append(coef)
        fitted_by[landmark], data_by[landmark] = fitted, data
        for model, prediction in fitted.predictions.items():
            c_index, mae = model_scorer(ref, prediction).score(None)
            metrics.append(
                {
                    "landmark": landmark,
                    "model": model,
                    "selected": model == selected.get(landmark),
                    "n_train": len(data.train),
                    "n_test": len(data.evaluate),
                    "n_test_paid": int(ref.event.sum()),
                    "tau": tau,
                    "uno_c": c_index,
                    "mae_po": mae,
                    "within_7_paid": within_days_share(ref, prediction),
                    **time_metrics(data.evaluate, prediction),
                }
            )
    return MainTestResult(
        pd.DataFrame(metrics, columns=TEST_METRIC_COLUMNS),
        pd.DataFrame(comparisons, columns=COMPARISON_COLUMNS),
        pd.DataFrame(infos),
        pd.concat(coefficients, ignore_index=True),
        fitted_by,
        data_by,
    )
