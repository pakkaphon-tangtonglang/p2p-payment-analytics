"""Weekly payment-day intervals with CQR (dynamic_intervals.py) against the no-model baseline.

Snapshots every Wednesday (payment_runs.snapshot_rows). Every set has its full 90-day
follow-up, so no outcome is censored before day 90:
- train: Wednesdays from February 2018 to CALIBRATION_FIRST (outcomes as of T);
- calibration: the last two Wednesdays whose 90 days end before T;
- test: TEST_SNAPSHOT, the first Wednesday after T and the only one the log follows for
  90 days. One week: the report says so.
Methods (each conformalized on the same calibration set):
- state baseline: train quantiles per item state (no model);
- quantile GBM without the vendor's implied payment terms;
- quantile GBM with them.
Run from the project root:
    python -m p2p.ml.dynamic_intervals_run
Writes reports/dynamic_intervals.md and reports/dynamic_intervals.parquet.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from p2p.ingest.xes import read_events
from p2p.ml.dynamic_intervals import (
    COVERAGE,
    HIGH_QUANTILE,
    HORIZON_DAYS,
    LOW_QUANTILE,
    FloatArray,
    conformal_interval,
    cqr_margin,
    days_to_payment,
    disjoint_by_po,
    group_margins,
    interval_summary,
    item_state,
    state_quantiles,
)
from p2p.ml.payment_runs import (
    CATEGORICAL,
    as_model_input,
    first_times,
    paid_times,
    terms_history,
    wednesdays,
)
from p2p.ml.payment_runs_run import FIRST_SNAPSHOT, build
from p2p.ml.signal_check import (
    THREE_WAY,
    events_before_split,
    outcomes_as_of,
    outcomes_full_log,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

REPORTS = Path("reports")
REPORT_MD = REPORTS / "dynamic_intervals.md"
TABLE = REPORTS / "dynamic_intervals.parquet"
CALIBRATION_FIRST = pd.Timestamp("2018-07-04T00:00:00Z")
CALIBRATION_LAST = pd.Timestamp("2018-07-11T00:00:00Z")  # + 90 days = 2018-10-09 < T
# E9: train and calibration from disjoint random halves of the POs
DISJOINT_CAL_SHARE = 0.5
DISJOINT_SEED = 2018
TEST_SNAPSHOT = pd.Timestamp("2018-10-17T00:00:00Z")  # + 90 days = 2019-01-15 < log end
VENDOR_FEATURES = ["vendor_terms", "vendor_terms_seen"]
MAX_ITER = 300  # fixed, not tuned (as payment_runs_run)
LEARNING_RATE = 0.1
MONDRIAN = "quantile GBM + vendor terms, margin per state"

log = logging.getLogger(__name__)


def three_way(outcomes: pd.DataFrame) -> pd.DataFrame:
    return outcomes.loc[outcomes["item_category"].isin(THREE_WAY)].reset_index(drop=True)


def with_target(rows: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    paid = paid_times(three_way(outcomes))[["case_id", "paid_ts"]]
    rows = rows.merge(paid, on="case_id", how="left", validate="many_to_one")
    rows["y"] = days_to_payment(rows["snapshot"], rows["paid_ts"])
    rows["state"] = item_state(rows)
    return rows


def quantile_model(quantile: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        categorical_features="from_dtype",
        max_iter=MAX_ITER,
        learning_rate=LEARNING_RATE,
        random_state=0,
    )


def gbm_bounds(
    train: pd.DataFrame,
    others: list[pd.DataFrame],
    categories: dict[str, list[str]],
    drop: list[str],
) -> list[tuple[FloatArray, FloatArray]]:
    """10% and 90% quantile predictions for each frame in `others`."""
    x_train = as_model_input(train, categories).drop(columns=drop)
    fits = [quantile_model(q).fit(x_train, train["y"]) for q in (LOW_QUANTILE, HIGH_QUANTILE)]
    out: list[tuple[FloatArray, FloatArray]] = []
    for frame in others:
        x = as_model_input(frame, categories).drop(columns=drop)
        low, high = (np.asarray(fit.predict(x), dtype=np.float64) for fit in fits)
        out.append((low, np.maximum(high, low)))
    return out


def baseline_bounds(
    train: pd.DataFrame, others: list[pd.DataFrame]
) -> list[tuple[FloatArray, FloatArray]]:
    low = state_quantiles(train["state"], train["y"].to_numpy(dtype=float), LOW_QUANTILE)
    high = state_quantiles(train["state"], train["y"].to_numpy(dtype=float), HIGH_QUANTILE)
    return [
        (
            frame["state"].map(low).to_numpy(dtype=float),
            frame["state"].map(high).to_numpy(dtype=float),
        )
        for frame in others
    ]


def evaluate(
    train: pd.DataFrame, cal: pd.DataFrame, test: pd.DataFrame, *, split_pos: bool = True
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Every method fit on train, conformalized on cal (two random disjoint groups of POs,
    dynamic_intervals.disjoint_by_po), scored on test: overall and by state rows. Adds each
    method's interval to `test` as low_<method> / high_<method>."""
    if split_pos:  # off when the caller already split by PO
        train, cal = disjoint_by_po(train, cal, DISJOINT_CAL_SHARE, DISJOINT_SEED)
    categories = {c: sorted(train[c].astype(str).unique().tolist()) for c in CATEGORICAL}
    methods = {
        "state baseline (no model)": baseline_bounds(train, [cal, test]),
        "quantile GBM, no vendor terms": gbm_bounds(
            train, [cal, test], categories, VENDOR_FEATURES
        ),
        "quantile GBM + vendor terms": gbm_bounds(train, [cal, test], categories, []),
    }
    y_cal, y_test = cal["y"].to_numpy(dtype=float), test["y"].to_numpy(dtype=float)
    overall: list[dict[str, object]] = []
    by_state: list[dict[str, object]] = []
    methods[MONDRIAN] = methods["quantile GBM + vendor terms"]
    for name, ((cal_low, cal_high), (test_low, test_high)) in methods.items():
        if name == MONDRIAN:
            margins = group_margins(cal_low, cal_high, y_cal, cal["state"], COVERAGE)
            margin = float(np.median(list(margins.values())))
            cal_margin = cal["state"].map(margins).to_numpy(dtype=float)
            test_margin = test["state"].map(margins).to_numpy(dtype=float)
        else:
            margin = cqr_margin(cal_low, cal_high, y_cal, COVERAGE)
            cal_margin = test_margin = np.asarray(margin)
        low, high = conformal_interval(test_low, test_high, test_margin)
        c_low, c_high = conformal_interval(cal_low, cal_high, cal_margin)
        overall.append(
            {
                "method": name,
                "cqr_margin_days": margin,
                "train_rows": len(train),
                "calibration_rows": len(cal),
                "coverage_calibration": interval_summary(y_cal, c_low, c_high)["coverage"],
                **interval_summary(y_test, low, high),
            }
        )
        for state, index in test.groupby("state").indices.items():
            by_state.append(
                {
                    "method": name,
                    "state": state,
                    **interval_summary(y_test[index], low[index], high[index]),
                }
            )
        test[f"low_{name}"], test[f"high_{name}"] = low, high

    return overall, by_state


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    before_t = events_before_split(events)
    system = ~events["activity"].str.startswith("Vendor creates")
    data_end = events.loc[system, "timestamp"].max()
    if TEST_SNAPSHOT + pd.Timedelta(days=HORIZON_DAYS) > data_end:
        msg = "the test snapshot is not followed for 90 days"
        raise ValueError(msg)
    train_outcomes = outcomes_as_of(before_t, SPLIT_CUTOFF)
    history = terms_history(first_times(before_t), paid_times(three_way(train_outcomes)))
    prior = float(history["log_lag"].mean())
    train_snaps = wednesdays(FIRST_SNAPSHOT, CALIBRATION_FIRST - pd.Timedelta(days=1))
    cal_snaps = wednesdays(CALIBRATION_FIRST, CALIBRATION_LAST)
    train = with_target(build(before_t, train_outcomes, train_snaps, prior), train_outcomes)
    cal = with_target(build(before_t, train_outcomes, cal_snaps, prior), train_outcomes)
    full = outcomes_full_log(events)
    test = with_target(build(events, full, [TEST_SNAPSHOT], prior), full)
    log.info("rows: train %d, calibration %d, test %d", len(train), len(cal), len(test))

    overall, by_state = evaluate(train, cal, test)
    overall_table = pd.DataFrame(overall)
    state_table = pd.DataFrame(by_state)
    best = MONDRIAN
    examples = test.sample(12, random_state=1)[
        ["state", f"low_{best}", f"high_{best}", "y"]
    ].rename(columns={f"low_{best}": "from_day", f"high_{best}": "to_day", "y": "paid_on_day"})
    REPORTS.mkdir(exist_ok=True)
    pd.concat(
        [overall_table.assign(table="overall"), state_table.assign(table="by_state")],
        ignore_index=True,
    ).to_parquet(TABLE, index=False)
    lines = [
        "# Weekly payment-day intervals (CQR)",
        "",
        "Every Wednesday each open 3-way item gets an 80% interval for the days until its first "
        "payment, from what is known at that moment. 91 = not within 90 days (later, deleted or "
        "never paid; B3, B10): an interval reaching it reads 'from day X, or later'. Quantile "
        "models: sklearn gradient boosting at 10% and 90%, fixed parameters; CQR margin "
        "(Romano, Patterson & Candes 2019) from the calibration set. No outcome is censored "
        "before day 90 in any set. The last method gives each item state its own margin "
        "(Mondrian conformal), so each state, not only the whole, is meant to get 80%; its "
        "`cqr_margin_days` is the median of the state margins.",
        "",
        f"Train: {len(train_snaps)} Wednesdays {train_snaps[0].date()} to "
        f"{train_snaps[-1].date()} ({len(train)} item-weeks). Calibration: {cal_snaps[0].date()} "
        f"and {cal_snaps[-1].date()} ({len(cal)}). Test: {TEST_SNAPSHOT.date()}, the only "
        f"Wednesday after T with 90 days of follow-up ({len(test)} open items): **one week, so "
        "read the test numbers as one draw**.",
        "",
        "`median_width_closed` = intervals with both ends within 90 days; "
        "`median_width_to_90` = every item, an open end counted to day 90.",
        "",
        markdown_table(overall_table),
        "",
        "## Width by where the item stands (test)",
        "",
        markdown_table(state_table),
        "",
        "## Examples (test, margin per state; 91 = later than day 90)",
        "",
        markdown_table(examples.reset_index(drop=True)),
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", REPORT_MD)


if __name__ == "__main__":
    main()
