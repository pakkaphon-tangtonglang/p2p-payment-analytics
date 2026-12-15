"""Build the serving bundle (serving.py) from the selected models fit on everything before T.

Train = 3-way items created before T, as of T (as the main test). Per landmark the C6
selection is refit and turned into plain numbers; the build stops unless the numbers
reproduce the fitted model's P(paid within 30/60/90 days) on every train row.
Alarm thresholds = the fold-2 tuned ones (decision log E3); interval levels = the conformal
levels of intervals.py (calibrated with a model fit before the fold-2 cutoff, an
approximation for this refit).
Vendor history = what was known at T. Needs reports/models_selection.parquet,
reports/alarms_thresholds.parquet and reports/intervals.parquet. Run from the project root:
    python -m p2p.ml.serving_build
Also refuses unless requests built from train rows encode as training did
(serving_parity.py). Writes models/serving_bundle.json.
"""

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml import features as ft
from p2p.ml.landmark_models import (
    AFT_PENALIZER,
    COX_PENALIZER,
    HORIZONS,
    EncodedColumn,
    LandmarkData,
    build_landmark_data,
    vendor_labels,
    with_category_flag,
    with_raw_features,
)
from p2p.ml.serving import (
    AFTER_GR,
    BASELINE_DAYS,
    BEFORE_GR,
    LEVEL_SOURCES,
    Bundle,
    LandmarkModel,
    VendorHistory,
    survival,
)
from p2p.ml.serving_parity import check_parity
from p2p.ml.signal_check import (
    MAE_HORIZON,
    SLOW_PRIOR,
    THREE_WAY,
    VENDOR_SMOOTHING,
    events_before_split,
    outcomes_as_of,
    slow_labels,
    vendor_slow_rate,
)
from p2p.ml.survival_adapters import aft_best, cox_stratified
from p2p.ml.thresholds import learn_thresholds
from p2p.ml.vendor_baseline import HistoryCurve, history_curves
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

FloatArray = npt.NDArray[np.float64]

REPORTS = Path("reports")
BUNDLE = Path("models/serving_bundle.json")
TOLERANCE = 1e-6
AFT_LOCATION = {"weibull": "lambda_", "lognormal": "mu_", "loglogistic": "alpha_"}
AFT_SCALE = {"weibull": "rho_", "lognormal": "sigma_", "loglogistic": "beta_"}

log = logging.getLogger(__name__)


def bundle_columns_from(columns: list[EncodedColumn]) -> list[dict[str, str]]:
    """Encoder columns as serving.Column fields (the vendor rate is read by its own name)."""
    return [
        {
            "name": c.name,
            "source": "vendor_slow_rate" if c.name == "vendor_slow_rate" else c.source,
            "kind": c.kind,
            "level": c.level,
        }
        for c in columns
    ]


def bundle_columns(data: LandmarkData) -> list[dict[str, str]]:
    return bundle_columns_from(data.encoder.columns)


def bundle_p_paid(model: LandmarkModel, frame: pd.DataFrame) -> FloatArray:
    """P(paid within HORIZONS) per row from the bundle's numbers alone."""
    x = frame[[c.name for c in model.columns]].to_numpy(dtype=np.float64)
    eta = x @ np.asarray(model.coefficients, dtype=np.float64) + model.intercept
    categories = frame["item_category"].to_numpy()
    rows = [
        1.0 - survival(model, float(eta[i]), str(categories[i]), HORIZONS)
        for i in range(len(frame))
    ]
    return np.vstack(rows)


def check_reproduced(model: LandmarkModel, frame: pd.DataFrame, expected: FloatArray) -> None:
    gap = float(np.abs(bundle_p_paid(model, frame) - expected).max())
    if gap > TOLERANCE:
        msg = f"{model.landmark}: bundle differs from the fitted model by {gap:.2e}"
        raise ValueError(msg)
    log.info(
        "%s %s reproduced on %d rows (max gap %.1e)", model.landmark, model.family, len(frame), gap
    )


def cox_model(data: LandmarkData, extras: dict[str, object]) -> LandmarkModel:
    features = data.encoder.names
    train = data.train
    fit = cox_stratified(train, train, features, "t", "event", "item_category", COX_PENALIZER)
    coefficients = fit.coefficients[features].to_numpy(dtype=np.float64)
    offsets = fit.log_partial_hazard - train[features].to_numpy(dtype=np.float64) @ coefficients
    if float(np.ptp(offsets)) > TOLERANCE:
        msg = "Cox log partial hazard is not linear in the features"
        raise ValueError(msg)
    days = np.arange(float(BASELINE_DAYS))
    model = LandmarkModel.model_validate(
        {
            "landmark": data.landmark,
            "family": "cox",
            "columns": bundle_columns(data),
            "coefficients": coefficients.tolist(),
            "train_means": train[features].mean().to_numpy(dtype=np.float64).tolist(),
            "intercept": float(offsets.mean()),
            "baseline_cumhaz": {k: c.at(days).tolist() for k, c in fit.baseline_cumhaz.items()},
            **extras,
        }
    )
    expected = np.empty((len(train), len(HORIZONS)))
    for category, curve in fit.baseline_cumhaz.items():
        target = (train["item_category"] == category).to_numpy()
        ratio = np.exp(fit.log_partial_hazard[target])
        expected[target] = 1.0 - np.exp(-np.outer(ratio, curve.at(HORIZONS)))
    check_reproduced(model, train, expected)
    return model


def aft_model(data: LandmarkData, extras: dict[str, object]) -> LandmarkModel:
    columns = [*data.encoder.names, "is_after_gr"]
    train = with_category_flag(data.train)
    fit = aft_best(train, train, columns, "t", "event", HORIZONS, AFT_PENALIZER)
    location, scale = AFT_LOCATION[fit.family], AFT_SCALE[fit.family]
    model = LandmarkModel.model_validate(
        {
            "landmark": data.landmark,
            "family": fit.family,
            "columns": [
                *bundle_columns(data),
                {"name": "is_after_gr", "source": "item_category", "kind": "after_gr"},
            ],
            "coefficients": [float(fit.coefficients[f"{location} {name}"]) for name in columns],
            "train_means": train[columns].mean().to_numpy(dtype=np.float64).tolist(),
            "intercept": float(fit.coefficients[f"{location} Intercept"]),
            "log_scale": float(fit.coefficients[f"{scale} Intercept"]),
            **extras,
        }
    )
    check_reproduced(model, train, fit.p_paid)
    return model


def vendor_history(
    train_events: pd.DataFrame, labels: pd.DataFrame
) -> tuple[dict[str, VendorHistory], float]:
    """Each vendor's slow rate and mean GR lag known strictly before T."""
    vendors = pd.Series(train_events["vendor"].dropna().unique(), name="vendor").astype(str)
    at_t = pd.Series(SPLIT_CUTOFF, index=vendors.index)
    rate = vendor_slow_rate(
        pd.DataFrame({"vendor": vendors, "create_ts": at_t}), labels, VENDOR_SMOOTHING, SLOW_PRIOR
    )
    gr_prior = ft.gr_lag_prior(train_events)
    lag = ft.vendor_mean_before(
        pd.DataFrame({"vendor": vendors, "at_ts": at_t}),
        ft.first_gr_lags(train_events),
        ft.GR_LAG_SMOOTHING,
        gr_prior,
    )
    history = {
        str(v): VendorHistory(slow_rate=float(r), mean_log_gr_lag=float(g))
        for v, r, g in zip(vendors, rate, lag, strict=True)
    }
    return history, gr_prior


def serving_curve(curve: HistoryCurve) -> dict[str, object]:
    """The bundle's form: a median past day 90 (or never reached) is None (B10)."""
    median = curve.median if curve.median <= MAE_HORIZON else None
    return {"p_paid": list(curve.p_paid), "median_days": median, "n_items": curve.n_items}


def history_extras(data: LandmarkData, events: pd.DataFrame) -> dict[str, object]:
    """Vendor and category Kaplan-Meier curves of the landmark's train rows (E6)."""
    vendors = events[["case_id", "vendor"]].drop_duplicates("case_id")
    train = data.train.merge(vendors, on="case_id", how="left", validate="one_to_one")
    by_vendor, by_category = history_curves(train)
    return {
        "vendor_curves": {v: serving_curve(c) for v, c in by_vendor.items()},
        "category_curves": {k: serving_curve(c) for k, c in by_category.items()},
    }


def report_extras(landmark: str, model: str) -> dict[str, object]:
    tuned = pd.read_parquet(REPORTS / "alarms_thresholds.parquet")
    threshold = tuned.loc[(tuned["landmark"] == landmark) & (tuned["model"] == model)]
    levels = pd.read_parquet(REPORTS / "intervals.parquet")
    conformal = levels.loc[(levels["landmark"] == landmark) & (levels["levels"] == "conformal")]
    if len(threshold) != 1 or len(conformal) != 1 or conformal["model"].iloc[0] != model:
        msg = f"{landmark}: rerun alarms_run and intervals_run for the selected model {model}"
        raise ValueError(msg)
    hi = float(conformal["hi"].iloc[0])
    return {
        "alarm_threshold": float(threshold["tuned_threshold"].iloc[0]),
        "interval_lo": float(conformal["lo"].iloc[0]),
        "interval_hi": None if np.isinf(hi) else hi,
    }


def known_levels(raws: list[pd.DataFrame]) -> dict[str, list[str]]:
    """Every level of the request's categorical fields seen in the train rows."""
    return {
        source: sorted({str(v) for raw in raws for v in raw[source].astype(str).unique()})
        for source in LEVEL_SOURCES
    }


def build(events: pd.DataFrame) -> Bundle:
    selection = pd.read_parquet(REPORTS / "models_selection.parquet")
    selected = dict(zip(selection["landmark"], selection["model"], strict=True))
    train_events = events_before_split(events)
    thresholds, _ = learn_thresholds(train_events, SPLIT_CUTOFF)
    system = ~events["activity"].str.startswith("Vendor creates")
    data_end = events.loc[system, "timestamp"].max() + pd.Timedelta(seconds=1)
    # rates read only labels known before the query time (T), as in the main test
    labels = vendor_labels(events, slow_labels(events, thresholds, as_of=data_end))
    outcomes = outcomes_as_of(train_events, SPLIT_CUTOFF)
    train_out = outcomes.loc[outcomes["item_category"].isin(THREE_WAY)].reset_index(drop=True)
    models: dict[str, LandmarkModel] = {}
    for landmark in ft.LANDMARKS:
        data = build_landmark_data(
            train_events, train_out, train_events, train_out, labels, landmark
        )
        model = selected[landmark]
        extras = report_extras(landmark, model) | history_extras(data, train_events)
        if model == "cox":
            models[landmark] = cox_model(data, extras)
        elif model == "aft":
            models[landmark] = aft_model(data, extras)
        else:
            msg = f"{landmark}: serving supports Cox and AFT, not {model!r}"
            raise ValueError(msg)
    vendors, gr_prior = vendor_history(train_events, labels)
    categories = thresholds["item_category"].astype(str).tolist()
    p75 = dict(zip(categories, thresholds["p75_days"].to_numpy(dtype=float).tolist(), strict=True))
    p90 = dict(zip(categories, thresholds["p90_days"].to_numpy(dtype=float).tolist(), strict=True))
    raws = {
        landmark: with_raw_features(train_out, train_events, landmark, gr_prior, labels)
        for landmark in ft.LANDMARKS
    }
    bundle = Bundle(
        trained_until=str(SPLIT_CUTOFF.date()),
        slow_prior=SLOW_PRIOR,
        gr_lag_prior=gr_prior,
        p75_days={c: p75[c] for c in (BEFORE_GR, AFTER_GR)},
        p90_days={c: p90[c] for c in (BEFORE_GR, AFTER_GR)},
        vendors=vendors,
        known_levels=known_levels(list(raws.values())),
        models=models,
    )
    for landmark, raw in raws.items():  # requests must encode as training did
        check_parity(bundle, raw, landmark)
        log.info("%s train/serve parity checked", landmark)
    return bundle


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    bundle = build(read_events(EVENTS_PARQUET))
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    BUNDLE.write_text(bundle.model_dump_json(), encoding="utf-8")
    log.info("wrote %s (%d vendors)", BUNDLE, len(bundle.vendors))


if __name__ == "__main__":
    main()
