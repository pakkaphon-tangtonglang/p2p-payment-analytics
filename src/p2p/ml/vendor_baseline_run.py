"""What the selected models add over a vendor-history lookup, on the main test.

Same train (3-way items created before T, as of T), same test (POs created from T), same
features, tau and metrics as landmark_models.run_test. Candidates per landmark: Kaplan-Meier
per category (the main test's reference), the vendor's own Kaplan-Meier curve
(vendor_baseline.py), and the selected model (reports/models_selection.parquet). Gains carry
two 95% bootstrap intervals: resampling whole POs (as the main test) and resampling whole
vendors (the top few vendors hold much of the data, so their items do not vary independently).
Also reported, for paid items within 90 days: mean absolute error of the predicted median
(clipped at 90) and the share within 7 days; and the share of all items whose predicted
median is past day 90.
This reads the test again, after selection: nothing here changes a choice.
Run from the project root:
    python -m p2p.ml.vendor_baseline_run
Writes reports/vendor_baseline.md and reports/vendor_baseline.parquet.
"""

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml import features as ft
from p2p.ml.landmark_models import (
    MAE_HORIZON,
    N_BOOTSTRAP,
    TEST_TAU,
    WITHIN_DAYS,
    SurvivalPrediction,
    aft_predict,
    build_landmark_data,
    cox_predict,
    km_predict,
    make_reference,
    model_scorer,
    usable_tau,
    vendor_labels,
)
from p2p.ml.signal_check import (
    SEED,
    THREE_WAY,
    events_before_split,
    outcomes_as_of,
    outcomes_full_log,
    po_bootstrap_counts,
    slow_labels,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.ml.thresholds import learn_thresholds
from p2p.ml.vendor_baseline import MIN_VENDOR_ITEMS, vendor_km_predict
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

REPORTS = Path("reports")
REPORT_MD = REPORTS / "vendor_baseline.md"
TABLE = REPORTS / "vendor_baseline.parquet"
SELECTION = REPORTS / "models_selection.parquet"

log = logging.getLogger(__name__)


def three_way(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["item_category"].isin(THREE_WAY)].reset_index(drop=True)


def paid_errors(
    t: npt.NDArray[np.float64], event: npt.NDArray[np.bool_], prediction: SurvivalPrediction
) -> dict[str, float]:
    paid = event & (t <= MAE_HORIZON)
    error = np.abs(np.minimum(prediction.median[paid], MAE_HORIZON) - t[paid])
    return {
        "mae_paid_days": float(error.mean()),
        "within_7_paid": float((error <= WITHIN_DAYS).mean()),
        "share_median_past_90": float((prediction.median > MAE_HORIZON).mean()),
    }


def interval(values: list[float]) -> tuple[float, float]:
    low, high = np.quantile(np.asarray(values), [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    selection = pd.read_parquet(SELECTION)
    selected = dict(zip(selection["landmark"], selection["model"], strict=True))
    train_events = events_before_split(events)
    thresholds, _ = learn_thresholds(train_events, SPLIT_CUTOFF)
    system = ~events["activity"].isin(["Vendor creates invoice", "Vendor creates debit memo"])
    data_end = events.loc[system, "timestamp"].max() + pd.Timedelta(seconds=1)
    labels = vendor_labels(events, slow_labels(events, thresholds, as_of=data_end))
    train_out = three_way(outcomes_as_of(train_events, SPLIT_CUTOFF))
    full = three_way(outcomes_full_log(events))
    test_out = full.loc[full["po_first_create_ts"] >= SPLIT_CUTOFF].reset_index(drop=True)
    vendors = events[["case_id", "vendor"]].drop_duplicates("case_id")

    rng = np.random.default_rng(SEED + 400)
    scores: list[dict[str, object]] = []
    gains: list[dict[str, object]] = []
    for landmark in ft.LANDMARKS:
        data = build_landmark_data(train_events, train_out, events, test_out, labels, landmark)
        train = data.train.merge(vendors, on="case_id", how="left", validate="one_to_one")
        test = data.evaluate.merge(vendors, on="case_id", how="left", validate="one_to_one")
        tau = usable_tau(train, test, TEST_TAU)
        ref = make_reference(train, test, tau)
        features = data.encoder.names
        model = selected[landmark]
        if model not in ("cox", "aft"):
            # km / xgbse would otherwise be scored as AFT under the label "selected (km)"
            msg = f"{landmark}: no scorer here for the selected model {model!r}"
            raise ValueError(msg)
        chosen = (
            cox_predict(train, test, features)[0]
            if model == "cox"
            else aft_predict(train, test, features)[0]
        )
        predictions = {
            "km per category": km_predict(train, test),
            "vendor history": vendor_km_predict(train, test),
            f"selected ({model})": chosen,
        }
        scorers = {name: model_scorer(ref, p) for name, p in predictions.items()}
        own = test["vendor"].map(train["vendor"].value_counts()).fillna(0) >= MIN_VENDOR_ITEMS
        for name, prediction in predictions.items():
            c_index, mae_po = scorers[name].score(None)
            scores.append(
                {
                    "landmark": landmark,
                    "candidate": name,
                    "n_test": len(test),
                    "tau": tau,
                    "uno_c": c_index,
                    "mae_po": mae_po,
                    **paid_errors(ref.t, ref.event, prediction),
                }
            )
        draws = {
            "PO": po_bootstrap_counts(test["purchasing_document"], N_BOOTSTRAP, rng),
            "vendor": po_bootstrap_counts(test["vendor"], N_BOOTSTRAP, rng),
        }
        base = scorers["vendor history"]
        top = scorers[f"selected ({model})"]
        c_full = top.score(None)[0] - base.score(None)[0]
        mae_full = base.score(None)[1] - top.score(None)[1]
        row: dict[str, object] = {
            "landmark": landmark,
            "selected": model,
            "share_with_own_vendor_curve": float(own.mean()),
            "c_gain_over_vendor": c_full,
            "mae_gain_over_vendor_days": mae_full,
        }
        for kind, counts in draws.items():
            c_draws: list[float] = []
            mae_draws: list[float] = []
            for count in counts:
                top_c, top_mae = top.score(count)
                base_c, base_mae = base.score(count)
                c_draws.append(top_c - base_c)
                mae_draws.append(base_mae - top_mae)
            row[f"c_gain_lo_{kind}"], row[f"c_gain_hi_{kind}"] = interval(c_draws)
            row[f"mae_gain_lo_{kind}"], row[f"mae_gain_hi_{kind}"] = interval(mae_draws)
        gains.append(row)
        log.info("%s done", landmark)

    score_table = pd.DataFrame(scores)
    gain_table = pd.DataFrame(gains)
    REPORTS.mkdir(exist_ok=True)
    score_table.to_parquet(TABLE, index=False)
    lines = [
        "# What the models add over the vendor's history",
        "",
        "Main test setup (train before T as of T, test = POs created from T; Uno's C at tau, "
        "MAE-PO as in `models.md`). `vendor history` = the vendor's own Kaplan-Meier curve on "
        f"the train set (vendors with at least {MIN_VENDOR_ITEMS} train items at the landmark; "
        "others get their category's curve). Read after selection: nothing here changes a "
        "choice. Not quite even: the model reads vendor_slow_rate as of each test item, the "
        "vendor curves are frozen at T (as served, the model's C drops by at most 0.002: "
        "`serving_test_gap.md`).",
        "",
        "`mae_paid_days` / `within_7_paid` = items paid within 90 days, |predicted median "
        "(clipped at 90) - actual|. `share_median_past_90` = all test items whose predicted "
        "median is past day 90 (their MAE-PO error is near zero whenever they are not paid "
        "within 90 days, which flatters MAE-PO).",
        "",
        markdown_table(score_table),
        "",
        "## Selected model minus vendor history (95% bootstrap: whole POs, whole vendors)",
        "",
        "C gain > 0 and MAE gain > 0 = the model is better.",
        "",
        markdown_table(gain_table),
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", REPORT_MD)


if __name__ == "__main__":
    main()
