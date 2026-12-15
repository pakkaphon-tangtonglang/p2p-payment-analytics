"""Fit and compare the landmark models, select per C6, score the main test once.

Run from the project root after the ingest step:
    python -m p2p.ml.landmark_models_run                # folds 2/3 + main test
    python -m p2p.ml.landmark_models_run --report-only  # rewrite reports/models.md
Writes reports/models.md, reports/models_*.parquet and
data/processed/marts/test_predictions.parquet.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml.landmark_models import (
    FOLD_TAU,
    HORIZONS,
    MAE_HORIZON,
    MIN_CENSORING_SURVIVAL,
    N_BOOTSTRAP,
    SELECTION_FOLDS,
    TEST_TAU,
    MainTestResult,
    run_folds,
    run_test,
    select_models,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

REPORTS = Path("reports")
REPORT_MD = REPORTS / "models.md"
FOLD_COMPARISONS = REPORTS / "models_fold_comparisons.parquet"
FOLD_INFO = REPORTS / "models_fold_info.parquet"
FOLD_ABLATIONS = REPORTS / "models_fold_ablations.parquet"
TEST_METRICS = REPORTS / "models_test_metrics.parquet"
TEST_COMPARISONS = REPORTS / "models_test_comparisons.parquet"
TEST_INFO = REPORTS / "models_test_info.parquet"
TEST_COEFFICIENTS = REPORTS / "models_test_coefficients.parquet"
SELECTION = REPORTS / "models_selection.parquet"
TEST_PREDICTIONS = Path("data/processed/marts/test_predictions.parquet")
TOP_TERMS = 12

log = logging.getLogger(__name__)


def main_test_predictions(result: MainTestResult) -> pd.DataFrame:
    """One row per test item x landmark x model: P(paid within 30/60/90) and the clipped
    median (B10: nothing past day 90)."""
    frames: list[pd.DataFrame] = []
    for landmark, fitted in result.predictions.items():
        ids = result.data[landmark].evaluate[["case_id", "item_category"]]
        for model, prediction in fitted.predictions.items():
            frame = ids.assign(landmark=landmark, model=model)
            for k, horizon in enumerate(HORIZONS):
                frame[f"p_paid_{int(horizon)}"] = prediction.p_paid[:, k]
            frame["median_days_clipped"] = np.minimum(prediction.median, MAE_HORIZON)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def top_terms(coefficients: pd.DataFrame) -> pd.DataFrame:
    cox = coefficients.loc[coefficients["model"] == "cox"].copy()
    cox["abs"] = cox["coef"].abs()
    top = (
        cox.sort_values(["landmark", "abs"], ascending=[True, False])
        .groupby("landmark")
        .head(TOP_TERMS)
    )
    return top[["landmark", "term", "coef"]].reset_index(drop=True)


def write_report(
    comparisons: pd.DataFrame,
    fold_info: pd.DataFrame,
    ablations: pd.DataFrame,
    selected: dict[str, str],
    test_metrics: pd.DataFrame,
    test_comparisons: pd.DataFrame,
    test_coefficients: pd.DataFrame,
) -> None:
    decide = comparisons[
        [
            "fold",
            "landmark",
            "base",
            "candidate",
            "c_gain",
            "c_gain_lo",
            "c_gain_hi",
            "mae_gain",
            "mae_gain_lo",
            "mae_gain_hi",
            "c_base",
            "c_candidate",
            "leak_alarm",
        ]
    ]
    families = fold_info[["fold", "landmark", "n_features", "aft_family"]]
    test_vs = test_comparisons.loc[
        test_comparisons["base"] == "km",
        [
            "landmark",
            "candidate",
            "c_gain",
            "c_gain_lo",
            "c_gain_hi",
            "mae_gain",
            "mae_gain_lo",
            "mae_gain_hi",
        ],
    ]
    lines = [
        "# Landmark models: KM vs Cox (Fine-Gray) vs AFT",
        "",
        "Rules locked before the results (decision log C4, C6): one model per landmark, 3-way"
        " categories only (2-way keeps Kaplan-Meier, C2). A model replaces the current choice"
        " only when the 95% PO-bootstrap CI of both gains (Uno's C and MAE-PO clipped at day"
        f" {MAE_HORIZON:.0f}) is above 0 in folds {', '.join(map(str, SELECTION_FOLDS))};"
        " order KM -> Cox -> AFT -> xgbse (the ML challenger), so the simpler model wins a"
        " tie. Folds use tau ="
        f" {FOLD_TAU:.0f} days and data before T = {SPLIT_CUTOFF.date()} only;"
        f" {N_BOOTSTRAP} bootstrap draws.",
        "",
        "## Selected model per landmark",
        "",
        *[f"- {landmark}: **{model}**" for landmark, model in selected.items()],
        "",
        "## Fold comparisons (decide the selection)",
        "",
        "`mae_gain` = (MAE base - MAE candidate) / MAE base. `leak_alarm` = candidate C > 0.90"
        " or MAE gain vs KM > 60% (C1).",
        "",
        markdown_table(decide),
        "",
        "AFT family by AIC on each fold's train:",
        "",
        markdown_table(families),
        "",
        "## Ablation (Cox without one feature group, folds; report only: C3, D8)",
        "",
        "`c_loss` = C of the full Cox minus C without the group; `mae_loss` = relative MAE"
        " increase. Near 0 = the group adds little.",
        "",
        markdown_table(ablations),
        "",
        "## Main test (reported once, after selection)",
        "",
        f"Train = 3-way items created before T, as of T. Test = POs created from T, followed to"
        f" the log's end. Uno's C at tau = the longest of 30/60/90 days (at most {TEST_TAU:.0f})"
        " that every test category is followed and where the test's censoring survival is"
        f" still >= {MIN_CENSORING_SURVIVAL} (E7: no IPCW weight above"
        f" {1 / MIN_CENSORING_SURVIVAL:.0f}; at day 90 only a few hundred L1/L2 items are still"
        " followed); column `tau`. AUC and Brier at"
        f" {', '.join(str(int(h)) for h in HORIZONS)} days under the same rule; NaN = not"
        " scorable. `within_7_paid` = paid items (t <= 90) whose clipped median is within 7"
        " days.",
        "",
        markdown_table(test_metrics),
        "",
        "Gains over KM on the test (95% PO-bootstrap CI):",
        "",
        "PO-bootstrap CIs treat POs as independent; items of one vendor are not, and"
        " whole-vendor CIs are 2-4 times wider (reports/vendor_baseline.md). Read narrow gains"
        " with that in mind.",
        "",
        markdown_table(test_vs),
        "",
        f"## Largest Cox terms on the test fit (top {TOP_TERMS} by |coef|)",
        "",
        "Fine-Gray coefficients: positive = paid sooner. For prediction only; not causal (B3).",
        "",
        markdown_table(top_terms(test_coefficients)),
        "",
    ]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--test-only", action="store_true", help="reuse the saved fold selection, rerun the test"
    )
    args = parser.parse_args()
    if not args.report_only:
        events = read_events(EVENTS_PARQUET)
        REPORTS.mkdir(parents=True, exist_ok=True)
        if not args.test_only:
            # saved before the test runs: the selection must not depend on the test
            folds = run_folds(events)
            selected = select_models(folds.comparisons)
            log.info("selected %s", selected)
            folds.comparisons.to_parquet(FOLD_COMPARISONS, index=False)
            folds.model_info.to_parquet(FOLD_INFO, index=False)
            folds.ablations.to_parquet(FOLD_ABLATIONS, index=False)
            pd.DataFrame({"landmark": list(selected), "model": list(selected.values())}).to_parquet(
                SELECTION, index=False
            )
        selection = pd.read_parquet(SELECTION)
        test = run_test(events, dict(zip(selection["landmark"], selection["model"], strict=True)))
        test.metrics.to_parquet(TEST_METRICS, index=False)
        test.comparisons.to_parquet(TEST_COMPARISONS, index=False)
        test.model_info.to_parquet(TEST_INFO, index=False)
        test.coefficients.to_parquet(TEST_COEFFICIENTS, index=False)
        TEST_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
        main_test_predictions(test).to_parquet(TEST_PREDICTIONS, index=False)
    selection = pd.read_parquet(SELECTION)
    selected = dict(zip(selection["landmark"], selection["model"], strict=True))
    write_report(
        pd.read_parquet(FOLD_COMPARISONS),
        pd.read_parquet(FOLD_INFO),
        pd.read_parquet(FOLD_ABLATIONS),
        selected,
        pd.read_parquet(TEST_METRICS),
        pd.read_parquet(TEST_COMPARISONS),
        pd.read_parquet(TEST_COEFFICIENTS),
    )
    log.info("wrote %s", REPORT_MD)


if __name__ == "__main__":
    main()
