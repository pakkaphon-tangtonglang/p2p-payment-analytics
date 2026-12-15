"""Backtest of the weekly CQR intervals (dynamic_intervals_run) over several test weeks.

The main run has one test week (the only Wednesday after T the log follows for 90 days).
Here each fold stands at a Wednesday W and uses only what was known at W:
- calibration: the last two Wednesdays whose 90 days of follow-up end by W;
- train: every Wednesday from February 2018 up to one week before calibration;
- test: the items open at W, scored on their next 90 days.
Pre-T folds: W from BACKTEST_FIRST to the last Wednesday whose 90 days end before T,
labels from the outcomes as of T (no payment after T can fall inside them). The post-T fold
is the main run's setup, repeated so all folds sit in one table.
Run from the project root:
    python -m p2p.ml.dynamic_intervals_backtest
Writes reports/dynamic_intervals_backtest.md.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml.dynamic_intervals import (
    COVERAGE,
    HORIZON_DAYS,
    conformal_interval,
    cqr_margin,
    disjoint_by_po,
    group_margins,
    interval_summary,
    split_by_po,
    week_blocks,
)
from p2p.ml.dynamic_intervals_run import (
    CALIBRATION_FIRST,
    CALIBRATION_LAST,
    DISJOINT_CAL_SHARE,
    DISJOINT_SEED,
    MONDRIAN,
    TEST_SNAPSHOT,
    evaluate,
    gbm_bounds,
    three_way,
    with_target,
)
from p2p.ml.payment_runs import CATEGORICAL, first_times, paid_times, terms_history, wednesdays
from p2p.ml.payment_runs_run import FIRST_SNAPSHOT, build
from p2p.ml.signal_check import events_before_split, outcomes_as_of, outcomes_full_log
from p2p.ml.signal_check_run import markdown_table
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

REPORT_MD = Path("reports") / "dynamic_intervals_backtest.md"
BACKTEST_FIRST = pd.Timestamp("2018-06-20T00:00:00Z")  # gives the first fold 5 train weeks
MIN_TRAIN_WEEKS = 4
CALIBRATION_SHARE = 0.25
SEED = 2018
LATEST = "latest 2 weeks"
BY_PO = "all weeks, split by PO"
CROSS = "weeks held out in turn"
N_BLOCKS = 4
SHOWN = ["quantile GBM + vendor terms", MONDRIAN]
WEEK = pd.Timedelta(days=7)
HORIZON = pd.Timedelta(days=HORIZON_DAYS)

log = logging.getLogger(__name__)


def fold_weeks(
    test_week: pd.Timestamp, first: pd.Timestamp
) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    """Train and calibration Wednesdays for a fold at `test_week`: both fully followed for
    90 days by then, calibration the latest two, train everything before them."""
    last_cal = wednesdays(test_week - HORIZON - WEEK, test_week - HORIZON)[-1]
    cal = [last_cal - WEEK, last_cal]
    train = wednesdays(first, last_cal - 2 * WEEK)
    if len(train) < MIN_TRAIN_WEEKS:
        msg = f"fold at {test_week.date()} has {len(train)} train weeks"
        raise ValueError(msg)
    return train, cal


def cross_week_evaluate(
    followed: pd.DataFrame, test: pd.DataFrame
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """GBM + vendor terms, calibrated by cross-fitting over week blocks: the POs are split
    at random into a fit half and a calibration half (E9); each calibration row is scored by
    a model fit on the fit half of the other blocks, the test by one fit on the whole fit
    half. No item is on both sides, and no calibration week is in its own model."""
    categories = {c: sorted(followed[c].astype(str).unique().tolist()) for c in CATEGORICAL}
    fit_half, cal_half = disjoint_by_po(followed, followed, DISJOINT_CAL_SHARE, DISJOINT_SEED)
    low = np.zeros(len(cal_half))
    high = np.zeros(len(cal_half))
    weeks = sorted(pd.Series(followed["snapshot"]).drop_duplicates().tolist())
    for block in week_blocks(weeks, N_BLOCKS):
        held = cal_half["snapshot"].isin(block).to_numpy()
        fit_rows = ~fit_half["snapshot"].isin(block).to_numpy()
        ((block_low, block_high),) = gbm_bounds(
            fit_half.loc[fit_rows].reset_index(drop=True),
            [cal_half.loc[held].reset_index(drop=True)],
            categories,
            [],
        )
        low[held], high[held] = block_low, block_high
    ((test_low, test_high),) = gbm_bounds(fit_half, [test], categories, [])
    followed = cal_half
    y_cal = followed["y"].to_numpy(dtype=float)
    y_test = test["y"].to_numpy(dtype=float)
    margins = group_margins(low, high, y_cal, followed["state"], COVERAGE)
    one = cqr_margin(low, high, y_cal, COVERAGE)
    choices = {
        "quantile GBM + vendor terms": (np.asarray(one), np.asarray(one), one),
        MONDRIAN: (
            followed["state"].map(margins).to_numpy(dtype=float),
            test["state"].map(margins).to_numpy(dtype=float),
            float(np.median(list(margins.values()))),
        ),
    }
    overall: list[dict[str, object]] = []
    by_state: list[dict[str, object]] = []
    for name, (cal_margin, test_margin, shown) in choices.items():
        c_low, c_high = conformal_interval(low, high, cal_margin)
        t_low, t_high = conformal_interval(test_low, test_high, test_margin)
        overall.append(
            {
                "method": name,
                "cqr_margin_days": shown,
                "coverage_calibration": interval_summary(y_cal, c_low, c_high)["coverage"],
                **interval_summary(y_test, t_low, t_high),
            }
        )
        for state, index in test.groupby("state").indices.items():
            by_state.append(
                {
                    "method": name,
                    "state": state,
                    **interval_summary(y_test[index], t_low[index], t_high[index]),
                }
            )
    return overall, by_state


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    before_t = events_before_split(events)
    known_at_t = outcomes_as_of(before_t, SPLIT_CUTOFF)
    history = terms_history(first_times(before_t), paid_times(three_way(known_at_t)))
    prior = float(history["log_lag"].mean())
    pre_t_weeks = wednesdays(BACKTEST_FIRST, SPLIT_CUTOFF - HORIZON)
    all_weeks = wednesdays(FIRST_SNAPSHOT, pre_t_weeks[-1])
    rows = with_target(build(before_t, known_at_t, all_weeks, prior), known_at_t)
    log.info("pre-T rows %d over %d Wednesdays", len(rows), len(all_weeks))

    overall: list[pd.DataFrame] = []
    by_state: list[pd.DataFrame] = []

    def run_fold(
        label: str, train: pd.DataFrame, cal: pd.DataFrame, test: pd.DataFrame, scheme: str
    ) -> None:
        fold_overall, fold_state = evaluate(train, cal, test, split_pos=scheme != BY_PO)
        tag = {"test_week": label, "calibration": scheme}
        overall.append(pd.DataFrame(fold_overall).assign(**tag))
        by_state.append(pd.DataFrame(fold_state).assign(**tag))

    def po_split(weeks: list[pd.Timestamp]) -> tuple[pd.DataFrame, pd.DataFrame]:
        followed = rows.loc[rows["snapshot"].isin(weeks)].reset_index(drop=True)
        return split_by_po(followed, CALIBRATION_SHARE, SEED)

    def cross(label: str, weeks: list[pd.Timestamp], test: pd.DataFrame) -> None:
        followed = rows.loc[rows["snapshot"].isin(weeks)].reset_index(drop=True)
        fold_overall, fold_state = cross_week_evaluate(followed, test)
        tag = {"test_week": label, "calibration": CROSS}
        overall.append(pd.DataFrame(fold_overall).assign(**tag))
        by_state.append(pd.DataFrame(fold_state).assign(**tag))

    for week in pre_t_weeks:
        train_weeks, cal_weeks = fold_weeks(week, FIRST_SNAPSHOT)
        test = rows.loc[rows["snapshot"] == week].reset_index(drop=True)
        run_fold(
            str(week.date()),
            rows.loc[rows["snapshot"].isin(train_weeks)].reset_index(drop=True),
            rows.loc[rows["snapshot"].isin(cal_weeks)].reset_index(drop=True),
            test,
            LATEST,
        )
        run_fold(str(week.date()), *po_split([*train_weeks, *cal_weeks]), test, BY_PO)
        cross(str(week.date()), [*train_weeks, *cal_weeks], test)
        log.info("fold %s done", week.date())

    main_train = wednesdays(FIRST_SNAPSHOT, CALIBRATION_FIRST - pd.Timedelta(days=1))
    main_cal = wednesdays(CALIBRATION_FIRST, CALIBRATION_LAST)
    full = outcomes_full_log(events)
    test = with_target(build(events, full, [TEST_SNAPSHOT], prior), full)
    after_t = f"{TEST_SNAPSHOT.date()} (after T)"
    run_fold(
        after_t,
        rows.loc[rows["snapshot"].isin(main_train)].reset_index(drop=True),
        rows.loc[rows["snapshot"].isin(main_cal)].reset_index(drop=True),
        test,
        LATEST,
    )
    run_fold(after_t, *po_split([*main_train, *main_cal]), test, BY_PO)
    cross(after_t, [*main_train, *main_cal], test)

    folds = pd.concat(overall, ignore_index=True)
    states = pd.concat(by_state, ignore_index=True)
    states["below_75"] = (states["coverage"] < 0.75).astype(int)
    summary = folds.groupby(["calibration", "method"], sort=False).agg(
        folds=("coverage", "size"),
        coverage_mean=("coverage", "mean"),
        coverage_min=("coverage", "min"),
        coverage_max=("coverage", "max"),
        width_to_90_mean=("median_width_to_90", "mean"),
        width_to_90_min=("median_width_to_90", "min"),
        width_to_90_max=("median_width_to_90", "max"),
    )
    # M5: a method is chosen on the pre-T folds only; the after-T week is read, not used
    pre_t = folds.loc[~folds["test_week"].str.contains("after T")]
    pre_t_summary = pre_t.groupby(["calibration", "method"], sort=False).agg(
        folds=("coverage", "size"),
        coverage_mean=("coverage", "mean"),
        coverage_min=("coverage", "min"),
        coverage_max=("coverage", "max"),
        width_to_90_mean=("median_width_to_90", "mean"),
    )
    per_fold = folds.loc[
        folds["method"].isin(SHOWN),
        ["test_week", "calibration", "method", "train_rows", "coverage", "median_width_to_90"],
    ]
    state_summary = states.groupby(["calibration", "method", "state"], sort=False).agg(
        coverage_mean=("coverage", "mean"),
        coverage_min=("coverage", "min"),
        folds_below_75=("below_75", "sum"),
        width_to_90_mean=("median_width_to_90", "mean"),
    )
    lines = [
        "# Backtest: weekly payment-day intervals over several weeks",
        "",
        "Each fold stands at a Wednesday W and uses only snapshots whose 90 days of follow-up "
        "end by W. Two ways to calibrate, on the same folds:",
        f"- `{LATEST}`: calibration = the last two such Wednesdays, train = the ones before "
        "(the main run's setup). Pre-T folds then have only 5 to 8 train weeks.",
        f"- `{BY_PO}`: every such Wednesday, split by purchase order "
        f"({CALIBRATION_SHARE:.0%} of POs to calibration). The calibration scores then see "
        "every week's shock (how big the coming payment runs are: the 10% point of days to "
        "payment moves between 1.5 and 22.5 days from one Wednesday to the next), not two. "
        "But the model's calendar features let it learn those same weeks, so this "
        "calibration is too hopeful: kept to show why it fails.",
        f"- `{CROSS}`: every such Wednesday, in {N_BLOCKS} blocks of consecutive weeks; each "
        "block is scored by a model fit on the other blocks, so every calibration score comes "
        "from a week the model never saw. The test is scored by one model fit on all of them "
        "(cross-conformal; GBM + vendor terms only).",
        "",
        "The after-T fold is the main run's week (2018-10-17). The vendor-terms prior is the "
        "mean over all items paid before T: one number, the same in every fold. Methods as in "
        "`dynamic_intervals.md`; 80% asked.",
        "",
        f"`{LATEST}` and `{CROSS}` (E9): the POs are split at random into two halves, one to "
        "fit and one to calibrate, so no item is on both sides. The same open item a week "
        "later has the same payment day shifted by 7: a model fit on it would have seen the "
        "calibration answer, the scores would come out too small and coverage short. In use "
        "the train weeks end 90 days before the week scored, so there it cannot happen. "
        "Dropping only the shared POs from train was tried and rejected: it keeps the items "
        "paid quickly and biased the model (coverage fell). The folds share most open items, "
        "so they are not independent draws: read the range, not only the mean.",
        "",
        "## Pre-T folds only (where a method may be chosen)",
        "",
        markdown_table(pre_t_summary.reset_index()),
        "",
        "## Over all folds (the after-T week included: read, do not choose on it)",
        "",
        markdown_table(summary.reset_index()),
        "",
        "## By fold (GBM + vendor terms)",
        "",
        markdown_table(per_fold.reset_index(drop=True)),
        "",
        "## By item state over the folds",
        "",
        markdown_table(state_summary.reset_index()),
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", REPORT_MD)


if __name__ == "__main__":
    main()
