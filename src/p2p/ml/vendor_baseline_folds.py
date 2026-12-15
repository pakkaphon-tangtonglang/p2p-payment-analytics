"""Would the C6 rule have kept the selected models if the vendor-history baseline had been a
candidate? Selection folds 2 and 3 only (events before T), as landmark_models.run_folds.

Candidates in order of simplicity: Kaplan-Meier per category -> vendor history -> the selected
model. A candidate replaces the current choice when the 95% PO-bootstrap lower bounds of its C
gain and relative MAE gain are above 0 in both folds (C6, `beats`). Asked after the main test
had shown the vendor baseline (reports/vendor_baseline.md): the answer is reported, it does not
change the served models.
Run from the project root:
    python -m p2p.ml.vendor_baseline_folds
Writes reports/vendor_baseline_folds.md.
"""

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml import features as ft
from p2p.ml.landmark_models import (
    FOLD_TAU,
    N_BOOTSTRAP,
    SELECTION_FOLDS,
    aft_predict,
    beats,
    build_landmark_data,
    cox_predict,
    km_predict,
    leak_alarm,
    make_reference,
    model_scorer,
    vendor_labels,
)
from p2p.ml.signal_check import (
    FOLD_CUTOFFS,
    SEED,
    events_before_split,
    outcomes_as_of,
    po_bootstrap_counts,
    slow_labels,
    split_fold,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.ml.thresholds import learn_thresholds
from p2p.ml.vendor_baseline import vendor_km_predict
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

REPORT_MD = Path("reports") / "vendor_baseline_folds.md"
SELECTION = Path("reports") / "models_selection.parquet"
VENDOR = "vendor history"

log = logging.getLogger(__name__)


def pair_row(
    fold: int,
    landmark: str,
    base: str,
    candidate: str,
    full: dict[str, tuple[float, float]],
    boot: dict[str, npt.NDArray[np.float64]],
) -> dict[str, object]:
    """C gain and relative MAE gain of candidate over base, with PO-bootstrap 95% bounds."""
    c_gains = boot[candidate][:, 0] - boot[base][:, 0]
    mae_gains = (boot[base][:, 1] - boot[candidate][:, 1]) / boot[base][:, 1]
    c_lo, c_hi = np.quantile(c_gains, [0.025, 0.975])
    mae_lo, mae_hi = np.quantile(mae_gains, [0.025, 0.975])
    (c_b, mae_b), (c_c, mae_c) = full[base], full[candidate]
    return {
        "fold": fold,
        "landmark": landmark,
        "base": base,
        "candidate": candidate,
        "c_base": c_b,
        "c_candidate": c_c,
        "c_gain_lo": float(c_lo),
        "c_gain_hi": float(c_hi),
        "mae_base": mae_b,
        "mae_candidate": mae_c,
        "mae_gain_lo": float(mae_lo),
        "mae_gain_hi": float(mae_hi),
        "leak_alarm": leak_alarm(c_c, (full["km"][1] - mae_c) / full["km"][1]),
    }


def choose(rows: pd.DataFrame, order: list[str]) -> str:
    """C6 on the given order: a candidate replaces the current one when `beats`."""
    current = order[0]
    for candidate in order[1:]:
        pair = rows.loc[(rows["base"] == current) & (rows["candidate"] == candidate)]
        if beats(pair):
            current = candidate
    return current


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = events_before_split(read_events(EVENTS_PARQUET))
    selection = pd.read_parquet(SELECTION)
    selected = dict(zip(selection["landmark"], selection["model"], strict=True))
    as_of_t = outcomes_as_of(events, SPLIT_CUTOFF)
    vendors = events[["case_id", "vendor"]].drop_duplicates("case_id")
    rng = np.random.default_rng(SEED + 500)
    rows: list[dict[str, object]] = []
    for fold in SELECTION_FOLDS:
        cutoff = FOLD_CUTOFFS[fold]
        thresholds, _ = learn_thresholds(events, cutoff)
        labels = vendor_labels(events, slow_labels(events, thresholds))
        train_out, valid_out = split_fold(outcomes_as_of(events, cutoff), as_of_t, cutoff)
        train_events = events.loc[events["timestamp"] < cutoff].reset_index(drop=True)
        for landmark in ft.LANDMARKS:
            data = build_landmark_data(train_events, train_out, events, valid_out, labels, landmark)
            train = data.train.merge(vendors, on="case_id", how="left", validate="one_to_one")
            valid = data.evaluate.merge(vendors, on="case_id", how="left", validate="one_to_one")
            ref = make_reference(train, valid, FOLD_TAU)
            model = selected[landmark]
            features = data.encoder.names
            if model not in ("cox", "aft"):
                # km / xgbse would otherwise be scored as AFT under the label "selected (km)"
                msg = f"{landmark}: no scorer here for the selected model {model!r}"
                raise ValueError(msg)
            chosen = (
                cox_predict(train, valid, features)[0]
                if model == "cox"
                else aft_predict(train, valid, features)[0]
            )
            predictions = {
                "km": km_predict(train, valid),
                VENDOR: vendor_km_predict(train, valid),
                model: chosen,
            }
            draws = po_bootstrap_counts(valid["purchasing_document"], N_BOOTSTRAP, rng)
            scorers = {name: model_scorer(ref, p) for name, p in predictions.items()}
            full = {name: s.score(None) for name, s in scorers.items()}
            boot = {name: np.array([s.score(c) for c in draws]) for name, s in scorers.items()}
            for base, candidate in (("km", VENDOR), (VENDOR, model), ("km", model)):
                rows.append(pair_row(fold, landmark, base, candidate, full, boot))
            log.info("fold %d %s done", fold, landmark)

    table = pd.DataFrame(rows)
    choices = [
        {
            "landmark": landmark,
            "selected_before": selected[landmark],
            "with_vendor_history": choose(group, ["km", VENDOR, selected[landmark]]),
        }
        for landmark, group in table.groupby("landmark", sort=True)
    ]
    lines = [
        "# Selection folds with the vendor-history baseline as a candidate",
        "",
        "Folds 2 and 3 (events before T), tau = 60, as the original selection. Order: KM per "
        "category -> vendor history -> the selected model; C6 (both CI lower bounds > 0 in both "
        "folds). Asked after the main test showed the vendor baseline: reported, not used to "
        "change the served models.",
        "",
        "## What C6 picks",
        "",
        markdown_table(pd.DataFrame(choices)),
        "",
        "## Gains (95% PO bootstrap; MAE gain relative to the base)",
        "",
        markdown_table(table),
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", REPORT_MD)


if __name__ == "__main__":
    main()
