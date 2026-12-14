"""Fixed model vs monthly retraining on monthly cohorts before T (drift.py).

Needs reports/models_selection.parquet. Run from the project root:
    python -m p2p.ml.drift_run
Writes reports/drift.md and reports/drift.parquet.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml import features as ft
from p2p.ml.drift import (
    COHORT_TAU,
    FIRST_COHORT,
    GAIN_COLUMNS,
    LAST_COHORT,
    STRATEGIES,
    WINDOW_MONTHS,
    cohort,
    gains_vs_fixed,
    month_starts,
    predict,
    recent,
    require_thresholds,
    verdict,
)
from p2p.ml.landmark_models import (
    N_BOOTSTRAP,
    LandmarkData,
    build_landmark_data,
    make_reference,
    vendor_labels,
)
from p2p.ml.signal_check import (
    SEED,
    THREE_WAY,
    events_before_split,
    outcomes_as_of,
    po_bootstrap_counts,
    slow_labels,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.ml.thresholds import learn_thresholds
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

REPORTS = Path("reports")
REPORT_MD = REPORTS / "drift.md"
TABLE = REPORTS / "drift.parquet"
SELECTION = REPORTS / "models_selection.parquet"

log = logging.getLogger(__name__)


def _three_way(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["item_category"].isin(THREE_WAY)].reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = events_before_split(read_events(EVENTS_PARQUET))
    selection = pd.read_parquet(SELECTION)
    models = dict(zip(selection["landmark"], selection["model"], strict=True))
    starts = month_starts(FIRST_COHORT, LAST_COHORT)
    as_of_t = _three_way(outcomes_as_of(events, SPLIT_CUTOFF))
    rng = np.random.default_rng(SEED + 200)

    # everything a model trained at `cutoff` may know: events, items and labels before it
    known: dict[pd.Timestamp, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for cutoff in starts:
        thresholds, _ = learn_thresholds(events, cutoff)
        require_thresholds(thresholds, cutoff)
        labels = vendor_labels(events, slow_labels(events, thresholds, as_of=SPLIT_CUTOFF))
        train_events = events.loc[events["timestamp"] < cutoff].reset_index(drop=True)
        known[cutoff] = (train_events, _three_way(outcomes_as_of(events, cutoff)), labels)

    rows: list[dict[str, object]] = []
    for landmark in ft.LANDMARKS:
        model = models[landmark]
        for start in starts:
            month = cohort(as_of_t, start)
            datasets: dict[str, LandmarkData] = {}
            for strategy in STRATEGIES:
                cutoff = FIRST_COHORT if strategy == "fixed" else start
                train_events, train_out, labels = known[cutoff]
                if strategy.startswith("monthly, last"):
                    train_out = recent(train_out, cutoff, WINDOW_MONTHS)
                datasets[strategy] = build_landmark_data(
                    train_events, train_out, events, month, labels, landmark
                )
            evaluate = datasets["fixed"].evaluate
            ref = make_reference(datasets["fixed"].train, evaluate, COHORT_TAU)
            draws = po_bootstrap_counts(evaluate["purchasing_document"], N_BOOTSTRAP, rng)
            predictions = {name: predict(model, data) for name, data in datasets.items()}
            label: dict[str, object] = {
                "landmark": landmark,
                "model": model,
                "cohort": start.strftime("%Y-%m"),
            }
            n_train = {name: len(data.train) for name, data in datasets.items()}
            cohort_rows = gains_vs_fixed(ref, predictions, n_train, draws, label)
            log.info("%s %s %s", landmark, label["cohort"], [r["c_index"] for r in cohort_rows])
            rows.extend(cohort_rows)
    table = pd.DataFrame(rows, columns=GAIN_COLUMNS)
    REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_parquet(TABLE, index=False)
    write_report(table, models)
    log.info("wrote %s", REPORT_MD)


def write_report(table: pd.DataFrame, models: dict[str, str]) -> None:
    chosen = ", ".join(f"{k}: {v}" for k, v in models.items())
    summary = [
        f"- {landmark}, {strategy}: {verdict(part, strategy)}"
        for landmark, part in table.groupby("landmark", sort=True)
        for strategy in STRATEGIES[1:]
    ]
    wide = table.pivot_table(
        index=["landmark", "cohort"], columns="strategy", values="c_index", aggfunc="first"
    )[list(STRATEGIES)]
    lines = [
        "# Does retraining help? (drift, data before T only)",
        "",
        f"Models: the C6 selection ({chosen}). Cohorts = 3-way items whose PO was created in"
        f" one month from {FIRST_COHORT:%Y-%m} to {LAST_COHORT:%Y-%m}, followed to T"
        f" ({SPLIT_CUTOFF.date()}). `fixed` = trained once on items created before"
        f" {FIRST_COHORT.date()}; `monthly` = retrained at each cohort's start on all history or"
        f" on the last {WINDOW_MONTHS} months. Uno's C at tau = {COHORT_TAU:.0f} days; gain over"
        " `fixed` with a paired PO-bootstrap 95% CI. The test after T is not used, so the"
        " answer can still decide how the final model is retrained.",
        "",
        "## Summary (CI of the gain over `fixed` above 0 = better, below 0 = worse)",
        "",
        *summary,
        "",
        "## Uno's C per cohort",
        "",
        markdown_table(wide.reset_index()),
        "",
        "## Gains with CIs",
        "",
        markdown_table(table),
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
