"""80% payment-day intervals: calibrate before T, check on the main test (intervals.py).

Model per landmark = the C6 selection, fit once on 3-way items created before the fold-2
cutoff. Calibration = items created from that cutoff to T, followed to T, of which only those
followed at least 90 days from their landmark count (their outcome within 90 days is known;
fold 3 alone is followed at most 76 days, so none of it qualifies). Test = POs created from
T, followed to the log's end; coverage on its items followed at least 90 days. Neither set is
used to fit.
Needs reports/models_selection.parquet. Run from the project root:
    python -m p2p.ml.intervals_run
Writes reports/intervals.md and reports/intervals.parquet.
"""

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml import features as ft
from p2p.ml.intervals import COVERAGE, INTERVAL_COLUMNS, day_bounds, interval_rows, survival_on_grid
from p2p.ml.landmark_models import build_landmark_data, vendor_labels
from p2p.ml.signal_check import (
    FOLD_CUTOFFS,
    THREE_WAY,
    events_before_split,
    landmark_rows,
    outcomes_as_of,
    outcomes_full_log,
    slow_labels,
    split_fold,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.ml.thresholds import learn_thresholds
from p2p.transform.cases import SPLIT_CUTOFF
from p2p.transform.run import EVENTS_PARQUET

REPORTS = Path("reports")
REPORT_MD = REPORTS / "intervals.md"
TABLE = REPORTS / "intervals.parquet"
SELECTION = REPORTS / "models_selection.parquet"
CALIBRATION_FOLD = 2  # fit before its cutoff; calibrate on everything from it to T
N_EXAMPLES = 8
SEED = 11

log = logging.getLogger(__name__)


def with_follow_up(data: pd.DataFrame, outcomes: pd.DataFrame, landmark: str) -> pd.DataFrame:
    """`follow_up` = days from the landmark to the set's cutoff, known for paid items too."""
    rows = landmark_rows(outcomes, landmark)
    start = 0.0 if landmark == "L0" else rows["l1_days" if landmark == "L1" else "l2_days"]
    days = pd.Series((rows["log_end_days"] - start).to_numpy(dtype=float), index=rows["case_id"])
    follow_up = data["case_id"].map(days)
    if follow_up.isna().any():
        msg = f"{landmark}: rows without a follow-up"
        raise ValueError(msg)
    return data.assign(follow_up=follow_up.to_numpy(dtype=float))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    selection = pd.read_parquet(SELECTION)
    models = dict(zip(selection["landmark"], selection["model"], strict=True))
    cutoff = FOLD_CUTOFFS[CALIBRATION_FOLD]
    before_t = events_before_split(events)
    thresholds, _ = learn_thresholds(before_t, cutoff)
    system = ~events["activity"].str.startswith("Vendor creates")
    data_end = events.loc[system, "timestamp"].max() + pd.Timedelta(seconds=1)
    # vendor rates use only labels known before each Create, so one label table serves all sets
    labels = vendor_labels(events, slow_labels(events, thresholds, as_of=data_end))
    train_out, cal_out = split_fold(
        outcomes_as_of(before_t, cutoff), outcomes_as_of(before_t, SPLIT_CUTOFF), cutoff
    )
    full = outcomes_full_log(events)
    test_out = full.loc[
        full["item_category"].isin(THREE_WAY) & (full["po_first_create_ts"] >= SPLIT_CUTOFF)
    ].reset_index(drop=True)
    train_events = before_t.loc[before_t["timestamp"] < cutoff].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, object]] = []
    examples: list[pd.DataFrame] = []
    for landmark in ft.LANDMARKS:
        model = models[landmark]
        cal = build_landmark_data(train_events, train_out, before_t, cal_out, labels, landmark)
        test = build_landmark_data(train_events, train_out, events, test_out, labels, landmark)
        if cal.encoder != test.encoder:
            msg = "calibration and test encoders differ although the train set is the same"
            raise ValueError(msg)
        both = replace(cal, evaluate=pd.concat([cal.evaluate, test.evaluate], ignore_index=True))
        cdf = 1.0 - survival_on_grid(model, both)
        cdf_cal, cdf_test = cdf[: len(cal.evaluate)], cdf[len(cal.evaluate) :]
        result, levels = interval_rows(
            landmark,
            model,
            cdf_cal,
            with_follow_up(cal.evaluate, cal_out, landmark),
            cdf_test,
            with_follow_up(test.evaluate, test_out, landmark),
        )
        rows.extend(result)
        log.info("%s: %s", landmark, result)
        paid = np.flatnonzero(test.evaluate["event"].to_numpy(dtype=bool))
        pick = np.sort(rng.choice(paid, size=min(N_EXAMPLES, len(paid)), replace=False))
        upper = day_bounds(cdf_test[pick], levels.hi) if np.isfinite(levels.hi) else np.inf
        examples.append(
            pd.DataFrame(
                {
                    "landmark": landmark,
                    "item_category": test.evaluate["item_category"].to_numpy()[pick],
                    "from_day": day_bounds(cdf_test[pick], levels.lo),
                    "to_day": upper,
                    "paid_on_day": test.evaluate["t"].to_numpy(dtype=float)[pick].round(1),
                }
            )
        )
    table = pd.DataFrame(rows, columns=INTERVAL_COLUMNS)
    REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_parquet(TABLE, index=False)
    write_report(table, pd.concat(examples, ignore_index=True), models)
    log.info("wrote %s", REPORT_MD)


def write_report(table: pd.DataFrame, examples: pd.DataFrame, models: dict[str, str]) -> None:
    chosen = ", ".join(f"{k}: {v}" for k, v in models.items())
    lines = [
        f"# {COVERAGE:.0%} payment-day intervals",
        "",
        f"Models: the C6 selection ({chosen}), fit on 3-way items created before"
        f" {FOLD_CUTOFFS[CALIBRATION_FOLD].date()}. Calibration: items created from then to"
        " T, followed to T; only those followed at least 90 days from their landmark count"
        " (`n_calibration`), so whether each was paid within 90 days, and when, is known."
        " Test: POs created from T, followed to the log's end; coverage counts its items"
        " followed at least 90 days (`n_test_followed`). Neither set is used to fit.",
        "",
        "`model's own` = between the model's 10% and 90% points. `conformal` = split-conformal"
        " levels lo/hi on the PIT values F_i(t_i) of the calibration items (Candes, Lei & Ren"
        " 2023, with the 90-day horizon as c0): at most 10% below lo and at most 10% above hi."
        " An item not paid within 90 days is covered when its interval is open above."
        " Coverage can come out above 80%: 'not paid within 90 days' is one outcome that many"
        " items share, and the levels cannot split it. This assumes the kind of item does not"
        " change with the calendar inside the calibration window (selection by follow-up is"
        " selection by date). `hi = inf` / `share_open_above`: the interval reads 'from day X,"
        " or later / not within 90 days'. Days stop at 90 (B10).",
        "",
        markdown_table(table),
        "",
        "## Examples (random paid test items, conformal interval)",
        "",
        markdown_table(examples),
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
