"""How the served bundle scores on the main test as it is deployed.

The main test (landmark_models.run_test) reads each test item's vendor history as of the item:
labels that became known after T count. The API reads one table frozen at T
(serving.Bundle.vendors). Both columns are the models' strongest inputs, so this scores the
bundle on the same test rows twice, with the main test's Uno C (tau 90, or 60 where a category
is followed less than 90 days: L2) and MAE-PO, but with the bundle's whole-day median grid:
  as tested:   vendor_slow_rate and gr_lag_vs_vendor as of each item (the main test's inputs)
  as deployed: both from the bundle, as a request would get them
Asked after the test (independent audit, 2026-12-14): reported, it changes nothing served.
Run from the project root:
    python -m p2p.ml.serving_test_gap
Writes reports/serving_test_gap.md.
"""

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml import features as ft
from p2p.ml.landmark_models import (
    TEST_TAU,
    SurvivalPrediction,
    make_reference,
    model_scorer,
    usable_tau,
    vendor_labels,
    with_raw_features,
)
from p2p.ml.serving import AFTER_GR, ANSWER_DAYS, HORIZONS, Bundle, LandmarkModel, survival
from p2p.ml.signal_check import (
    MAE_HORIZON,
    events_before_split,
    outcomes_as_of,
    outcomes_full_log,
    slow_labels,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.ml.thresholds import learn_thresholds
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

FloatArray = npt.NDArray[np.float64]

BUNDLE = Path("models/serving_bundle.json")
REPORT_MD = Path("reports") / "serving_test_gap.md"
THREE_WAY = ("3-way match, invoice before GR", "3-way match, invoice after GR")

log = logging.getLogger(__name__)


def design_matrix(model: LandmarkModel, raw: pd.DataFrame) -> FloatArray:
    """serving.encode_state for every row of `raw` (raw feature names as columns)."""
    columns: list[FloatArray] = []
    for column in model.columns:
        values = raw[column.source]
        if column.kind == "dummy":
            encoded = (values.astype(str) == column.level).to_numpy(dtype=np.float64)
        elif column.kind == "after_gr":
            encoded = (values == AFTER_GR).to_numpy(dtype=np.float64)
        elif column.kind == "log1p":
            encoded = np.log1p(values.to_numpy(dtype=np.float64))
        else:
            encoded = values.to_numpy(dtype=np.float64)
        columns.append(encoded)
    return np.column_stack(columns)


def bundle_prediction(model: LandmarkModel, raw: pd.DataFrame) -> SurvivalPrediction:
    """P(paid within HORIZONS) and the median (MAE_HORIZON when past day 90) per row."""
    eta = design_matrix(model, raw) @ np.asarray(model.coefficients) + model.intercept
    categories = raw["item_category"].astype(str).to_numpy()
    cdf = np.empty((len(raw), len(ANSWER_DAYS)))
    for i in range(len(raw)):
        cdf[i] = 1.0 - survival(model, float(eta[i]), str(categories[i]), ANSWER_DAYS)
    p_paid = cdf[:, list(HORIZONS)]
    reached = cdf >= 0.5 - 1e-12
    median = np.where(reached.any(axis=1), ANSWER_DAYS[reached.argmax(axis=1)], MAE_HORIZON)
    return SurvivalPrediction(p_paid=p_paid, median=np.asarray(median, dtype=np.float64))


def as_deployed(raw: pd.DataFrame, bundle: Bundle, own_log_lag: pd.Series) -> pd.DataFrame:
    """The two vendor-history inputs from the bundle's frozen table (serving.raw_features)."""
    frozen = raw.copy()
    vendors = frozen["vendor"].astype(str)
    frozen["vendor_slow_rate"] = vendors.map(
        {v: h.slow_rate for v, h in bundle.vendors.items()}
    ).fillna(bundle.slow_prior)
    if "gr_lag_vs_vendor" in frozen.columns:
        norm = vendors.map({v: h.mean_log_gr_lag for v, h in bundle.vendors.items()}).fillna(
            bundle.gr_lag_prior
        )
        # L1 is the GR itself; at L2 the GR may not have happened yet (features.py)
        seen = frozen["ir_before_gr"] == 0.0 if "ir_before_gr" in frozen.columns else True
        frozen["gr_lag_vs_vendor"] = np.where(seen, own_log_lag - norm, 0.0)
    return frozen


def own_lags(events: pd.DataFrame, case_ids: pd.Series) -> pd.Series:
    lags = ft.first_gr_lags(events)[["case_id", "log_lag"]]
    rows = pd.DataFrame({"case_id": case_ids.to_numpy()})
    merged = rows.merge(lags, on="case_id", how="left", validate="one_to_one")
    return merged["log_lag"].fillna(0.0)


def score(
    raw: pd.DataFrame, model: LandmarkModel, ref_train: pd.DataFrame
) -> tuple[float, float, float]:
    tau = usable_tau(ref_train, raw, TEST_TAU)
    ref = make_reference(ref_train, raw, tau)
    c_index, mae = model_scorer(ref, bundle_prediction(model, raw)).score(None)
    return tau, float(c_index), float(mae)


def run(events: pd.DataFrame, bundle: Bundle) -> pd.DataFrame:
    train_events = events_before_split(events)
    thresholds, _ = learn_thresholds(train_events, SPLIT_CUTOFF)
    system = ~events["activity"].isin(["Vendor creates invoice", "Vendor creates debit memo"])
    data_end = events.loc[system, "timestamp"].max() + pd.Timedelta(seconds=1)
    labels = vendor_labels(events, slow_labels(events, thresholds, as_of=data_end))
    train_out = outcomes_as_of(train_events, SPLIT_CUTOFF)
    train_out = train_out.loc[train_out["item_category"].isin(THREE_WAY)].reset_index(drop=True)
    full = outcomes_full_log(events)
    full = full.loc[full["item_category"].isin(THREE_WAY)]
    test_out = full.loc[full["po_first_create_ts"] >= SPLIT_CUTOFF].reset_index(drop=True)
    gr_prior = ft.gr_lag_prior(train_events)
    rows: list[dict[str, object]] = []
    for landmark in ft.LANDMARKS:
        train = with_raw_features(train_out, train_events, landmark, gr_prior, labels)
        tested = with_raw_features(test_out, events, landmark, gr_prior, labels)
        deployed = as_deployed(tested, bundle, own_lags(events, tested["case_id"]))
        model = bundle.models[landmark]
        for inputs, frame in (("as tested", tested), ("as deployed", deployed)):
            tau, c_index, mae = score(frame, model, train)
            rows.append(
                {
                    "landmark": landmark,
                    "model": model.family,
                    "vendor_inputs": inputs,
                    "n_test": len(frame),
                    "tau": tau,
                    "uno_c": c_index,
                    "mae_po": mae,
                }
            )
            log.info("%s %s: C %.3f MAE %.1f", landmark, inputs, c_index, mae)
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    bundle = Bundle.model_validate_json(BUNDLE.read_text(encoding="utf-8"))
    table = run(read_events(EVENTS_PARQUET), bundle)
    REPORT_MD.write_text(
        "# The served bundle on the main test, as tested and as deployed\n\n"
        "Same test rows and model as the main test, Uno C at the main test's tau (90; 60 at "
        "L2, where a category is followed less than 90 days) and MAE-PO clipped at day 90. The "
        "bundle reads medians on whole days, as the API does, so the *as tested* MAE-PO differs "
        "from reports/models.md by up to 0.12 day: compare the two rows of each landmark here, "
        "not across reports. *as tested*: the vendor's slow rate and GR lag norm as of each "
        "item, as the main test read them. *as deployed*: both from the bundle's table frozen "
        "at T, as the API reads them. Asked after the test (independent audit, 2026-12-14); "
        "it changes nothing served.\n\n" + markdown_table(table) + "\n",
        encoding="utf-8",
    )
    log.info("wrote %s", REPORT_MD)


if __name__ == "__main__":
    main()
