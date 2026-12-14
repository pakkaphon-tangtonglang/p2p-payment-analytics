"""Weekly "paid in this run?" classifier vs the state baseline (payment_runs.py).

Run from the project root:
    python -m p2p.ml.payment_runs_run
Writes reports/payment_runs.md and reports/payment_runs_*.parquet.
"""

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from p2p.ingest.xes import read_events
from p2p.ml.payment_runs import (
    CATEGORICAL,
    WINDOW,
    as_model_input,
    delete_marks,
    first_times,
    fit_state_baseline,
    paid_times,
    snapshot_rows,
    terms_history,
    wednesdays,
)
from p2p.ml.signal_check import (
    N_BOOTSTRAP,
    SEED,
    THREE_WAY,
    events_before_split,
    outcomes_as_of,
    outcomes_full_log,
    po_bootstrap_counts,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

REPORTS = Path("reports")
REPORT_MD = REPORTS / "payment_runs.md"
OVERALL = REPORTS / "payment_runs_overall.parquet"
WEEKLY = REPORTS / "payment_runs_weekly.parquet"
FIRST_SNAPSHOT = pd.Timestamp("2018-02-07T00:00:00Z")  # the log starts in January 2018
MAX_ITER = 300  # fixed, not tuned
LEARNING_RATE = 0.1

log = logging.getLogger(__name__)


def _three_way(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["item_category"].isin(THREE_WAY)].reset_index(drop=True)


def build(
    events: pd.DataFrame, outcomes: pd.DataFrame, snapshots: list[pd.Timestamp], prior: float
) -> pd.DataFrame:
    items = first_times(events)
    paid = paid_times(_three_way(outcomes))
    history = terms_history(items, paid)
    marks = delete_marks(events)
    frames = [snapshot_rows(s, paid, items, history, prior, marks) for s in snapshots]
    return pd.concat(frames, ignore_index=True)


def scores(
    label: npt.NDArray[np.int64],
    p: npt.NDArray[np.float64],
    weight: npt.NDArray[np.float64] | None = None,
) -> tuple[float, float]:
    return (
        float(roc_auc_score(label, p, sample_weight=weight)),
        float(brier_score_loss(label, p, sample_weight=weight)),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    before_t = events_before_split(events)
    system = ~events["activity"].str.startswith("Vendor creates")
    data_end = events.loc[system, "timestamp"].max()
    train_snaps = wednesdays(FIRST_SNAPSHOT, SPLIT_CUTOFF - WINDOW)
    test_snaps = wednesdays(SPLIT_CUTOFF, data_end - WINDOW)

    train_outcomes = outcomes_as_of(before_t, SPLIT_CUTOFF)
    train_history = terms_history(first_times(before_t), paid_times(_three_way(train_outcomes)))
    prior = float(train_history["log_lag"].mean())
    train = build(before_t, train_outcomes, train_snaps, prior)
    test = build(events, outcomes_full_log(events), test_snaps, prior)
    log.info(
        "rows: train %d (%d weeks), test %d (%d weeks)",
        len(train),
        len(train_snaps),
        len(test),
        len(test_snaps),
    )

    baseline = fit_state_baseline(train)
    categories = {c: sorted(train[c].astype(str).unique().tolist()) for c in CATEGORICAL}
    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        max_iter=MAX_ITER,
        learning_rate=LEARNING_RATE,
        random_state=0,
    )
    model.fit(as_model_input(train, categories), train["paid_this_run"].to_numpy(dtype=int))
    test["p_baseline"] = baseline.predict(test)
    test["p_model"] = model.predict_proba(as_model_input(test, categories))[:, 1]

    label = test["paid_this_run"].to_numpy(dtype=int)
    rng = np.random.default_rng(SEED + 300)
    draws = po_bootstrap_counts(test["purchasing_document"], N_BOOTSTRAP, rng)
    rows: list[dict[str, object]] = []
    full = {
        name: scores(label, test[f"p_{name}"].to_numpy(dtype=float))
        for name in ("baseline", "model")
    }
    boot = {
        name: np.array(
            [scores(label, test[f"p_{name}"].to_numpy(dtype=float), c.astype(float)) for c in draws]
        )
        for name in ("baseline", "model")
    }
    auc_gain = boot["model"][:, 0] - boot["baseline"][:, 0]
    brier_gain = boot["baseline"][:, 1] - boot["model"][:, 1]
    for name in ("baseline", "model"):
        rows.append({"predictor": name, "auc": full[name][0], "brier": full[name][1]})
    overall = pd.DataFrame(rows)
    gains = pd.DataFrame(
        {
            "auc_gain": [full["model"][0] - full["baseline"][0]],
            "auc_gain_lo": [float(np.quantile(auc_gain, 0.025))],
            "auc_gain_hi": [float(np.quantile(auc_gain, 0.975))],
            "brier_gain": [full["baseline"][1] - full["model"][1]],
            "brier_gain_lo": [float(np.quantile(brier_gain, 0.025))],
            "brier_gain_hi": [float(np.quantile(brier_gain, 0.975))],
            **week_block_interval(test, label, rng),
        }
    )
    weekly = weekly_table(test)
    REPORTS.mkdir(parents=True, exist_ok=True)
    overall.to_parquet(OVERALL, index=False)
    weekly.to_parquet(WEEKLY, index=False)
    write_report(overall, gains, weekly, test, len(train), len(train_snaps), len(test_snaps))
    log.info("wrote %s", REPORT_MD)


def week_block_interval(
    test: pd.DataFrame, label: npt.NDArray[np.int64], rng: np.random.Generator
) -> dict[str, list[float]]:
    """AUC gain with whole weeks resampled: the weeks differ far more than the POs inside them
    (run sizes, the year-end move), so this interval is the honest one for "another quarter"."""
    draws = po_bootstrap_counts(test["snapshot"].astype(str), N_BOOTSTRAP, rng)
    gains = [
        scores(label, test["p_model"].to_numpy(dtype=float), c.astype(float))[0]
        - scores(label, test["p_baseline"].to_numpy(dtype=float), c.astype(float))[0]
        for c in draws
    ]
    low, high = np.quantile(np.asarray(gains), [0.025, 0.975])
    return {"auc_gain_lo_weeks": [float(low)], "auc_gain_hi_weeks": [float(high)]}


def weekly_table(test: pd.DataFrame) -> pd.DataFrame:
    """Per snapshot: open items, paid share, AUC of both, and the run list a clerk would get:
    precision / recall of "paid this run" at P >= 0.5."""
    rows: list[dict[str, object]] = []
    for snapshot, part in test.groupby("snapshot", sort=True):
        label = part["paid_this_run"].to_numpy(dtype=bool)
        flagged = part["p_model"].to_numpy() >= 0.5
        rows.append(
            {
                "snapshot": str(snapshot)[:10],
                "open_items": len(part),
                "paid_this_run": int(label.sum()),
                "auc_baseline": float(roc_auc_score(label, part["p_baseline"])),
                "auc_model": float(roc_auc_score(label, part["p_model"])),
                "predicted_paid": int(flagged.sum()),
                "precision": float(label[flagged].mean()) if flagged.any() else float("nan"),
                "recall": float(flagged[label].mean()) if label.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    overall: pd.DataFrame,
    gains: pd.DataFrame,
    weekly: pd.DataFrame,
    test: pd.DataFrame,
    n_train: int,
    weeks_train: int,
    weeks_test: int,
) -> None:
    label = test["paid_this_run"].to_numpy(dtype=bool)
    with_ir = test["has_ir"].to_numpy(dtype=float) == 1.0
    lines = [
        "# Payment runs: will an open item be paid in this week's run?",
        "",
        "Payments come in weekly runs, mostly on a Thursday and in some months on a Friday"
        " (the per-month weekday shares are computed in sql/08_throughput.sql and shown in"
        " reports/da.md; they are not repeated here so they cannot go stale)."
        " Every Wednesday 00:00 UTC each open 3-way item (created,"
        " not paid, not deleted) gets P(paid in the next 7 days) from what is known at that"
        " moment.",
        "",
        f"Train: {n_train} item-weeks from {weeks_train} Wednesdays before T (windows end"
        f" before T, outcomes as of T). Test: {len(test)} item-weeks from {weeks_test}"
        " Wednesdays from T on, full log. Baseline = paid share per state cell (category x has"
        " GR x has IR x weeks since IR) on train. Model = gradient boosting (sklearn, fixed"
        " parameters, not tuned) on the state, age, item attributes and the vendor's implied"
        " payment terms (mean log IR-to-payment lag of its items paid before the snapshot),"
        " plus the run calendar known at the snapshot (share of the last 4 weeks' payments made"
        " in each of those weeks, and the day of the month).",
        "",
        "Known limit: the train weeks (February to October 2018) hold no year-end holiday, so the"
        " model cannot know that the year-end run moves. Accounts payable knows its run"
        " calendar in advance; in production that calendar should be an input.",
        "",
        f"Test paid share per item-week: {label.mean():.3f}; among items with an IR:"
        f" {label[with_ir].mean():.3f}; without one: {label[~with_ir].mean():.3f}.",
        "",
        "## Overall on the test",
        "",
        markdown_table(overall),
        "",
        "Model minus baseline, 95% bootstrap CI (Brier gain > 0 = model better): `_lo` / `_hi`"
        " resample whole POs; `_lo_weeks` / `_hi_weeks` resample whole weeks (13 of them, which"
        " differ far more than POs do).",
        "",
        markdown_table(gains),
        "",
        "## Per week (the run list: items with P >= 0.5)",
        "",
        markdown_table(weekly),
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
