"""Tune the alarm threshold on fold 2, report the alarm policies on fold 3 (decision log D4-D7).

Needs reports/models_selection.parquet (p2p.ml.landmark_models_run) and
data/processed/marts/rule_first_hits.parquet (p2p.rules.first_hits). Run from the project root:
    python -m p2p.ml.alarms_run
Writes reports/alarms.md and reports/alarms_*.parquet.
"""

import logging
from pathlib import Path

import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml.alarms import (
    POLICY_COLUMNS,
    REPORT_FOLD,
    SENSITIVITY_COLUMNS,
    TUNE_FOLD,
    AlarmSet,
    CostParams,
    analytic_threshold,
    breakeven_ratio,
    fold_alarm_sets,
    policy_rows,
    sensitivity,
    sign_holds,
    tune_threshold,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.transform.run import EVENTS_PARQUET

REPORTS = Path("reports")
REPORT_MD = REPORTS / "alarms.md"
SELECTION = REPORTS / "models_selection.parquet"
FIRST_HITS = Path("data/processed/marts/rule_first_hits.parquet")
POLICIES = REPORTS / "alarms_policies.parquet"
GRID = REPORTS / "alarms_sensitivity.parquet"
THRESHOLDS = REPORTS / "alarms_thresholds.parquet"
CALIBRATION = REPORTS / "alarms_calibration.parquet"

log = logging.getLogger(__name__)


def calibration(alarm_set: AlarmSet, model: str) -> list[dict[str, object]]:
    """Mean P(slow) vs the observed slow share, overall and per fifth of P(slow)."""
    p = alarm_set.p_slow[model]
    bins = pd.qcut(p, 5, labels=False, duplicates="drop")
    frame = pd.DataFrame({"p": p, "slow": alarm_set.slow.astype(float), "bin": bins})
    rows: list[dict[str, object]] = [
        {
            "landmark": alarm_set.landmark,
            "model": model,
            "group": "all",
            "n": len(frame),
            "mean_p_slow": frame["p"].mean(),
            "slow_share": frame["slow"].mean(),
        }
    ]
    for position, (_, part) in enumerate(frame.groupby("bin", sort=True), start=1):
        rows.append(
            {
                "landmark": alarm_set.landmark,
                "model": model,
                "group": f"fifth {position}",
                "n": len(part),
                "mean_p_slow": part["p"].mean(),
                "slow_share": part["slow"].mean(),
            }
        )
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    selection = pd.read_parquet(SELECTION)
    models = dict(zip(selection["landmark"], selection["model"], strict=True))
    first_hits = pd.read_parquet(FIRST_HITS)
    base = CostParams()

    tuned: list[dict[str, object]] = []
    for alarm_set in fold_alarm_sets(events, TUNE_FOLD, models, first_hits):
        for model, p in alarm_set.p_slow.items():
            tuned.append(
                {
                    "landmark": alarm_set.landmark,
                    "model": model,
                    "tuned_threshold": tune_threshold(p, alarm_set.slow, alarm_set.rule_hit, base),
                    "n_tune": len(p),
                    "tune_slow_share": float(alarm_set.slow.mean()),
                }
            )
    thresholds = pd.DataFrame(tuned)
    log.info("tuned thresholds\n%s", thresholds.to_string())

    policies: list[dict[str, object]] = []
    grid: list[dict[str, object]] = []
    calib: list[dict[str, object]] = []
    breakeven: list[dict[str, object]] = []
    for alarm_set in fold_alarm_sets(events, REPORT_FOLD, models, first_hits):
        for model in alarm_set.p_slow:
            row = thresholds.loc[
                (thresholds["landmark"] == alarm_set.landmark) & (thresholds["model"] == model)
            ]
            theta = float(row["tuned_threshold"].iloc[0])
            policies.extend(
                {**r, "threshold_kind": "tuned on fold 2"}
                for r in policy_rows(alarm_set, model, theta, base)
            )
            policies.extend(
                {**r, "threshold_kind": "cost formula q*"}
                for r in policy_rows(alarm_set, model, analytic_threshold(base), base)
            )
            grid.extend(sensitivity(alarm_set, model))
            calib.extend(calibration(alarm_set, model))
            breakeven.append(
                {
                    "landmark": alarm_set.landmark,
                    "model": model,
                    "breakeven_ratio": breakeven_ratio(alarm_set, model),
                }
            )
    policy_frame = pd.DataFrame(policies, columns=[*POLICY_COLUMNS, "threshold_kind"])
    grid_frame = pd.DataFrame(grid, columns=SENSITIVITY_COLUMNS)
    calib_frame = pd.DataFrame(calib)
    REPORTS.mkdir(parents=True, exist_ok=True)
    policy_frame.to_parquet(POLICIES, index=False)
    grid_frame.to_parquet(GRID, index=False)
    thresholds.to_parquet(THRESHOLDS, index=False)
    calib_frame.to_parquet(CALIBRATION, index=False)
    write_report(thresholds, policy_frame, grid_frame, calib_frame, pd.DataFrame(breakeven), models)
    log.info("wrote %s", REPORT_MD)


def write_report(
    thresholds: pd.DataFrame,
    policies: pd.DataFrame,
    grid: pd.DataFrame,
    calib: pd.DataFrame,
    breakeven: pd.DataFrame,
    models: dict[str, str],
) -> None:
    base = CostParams()
    selected = [f"{landmark}: {model}" for landmark, model in models.items()]
    selected_grid = grid.loc[grid["model"] == grid["landmark"].map(models)]
    heat = selected_grid.loc[
        (selected_grid["alarm_minutes"] == base.alarm) & (selected_grid["compensation"] == 0.0)
    ].pivot_table(index=["landmark", "ratio"], columns="effectiveness", values="saving_vs_rules")
    heat.columns = [f"eff {c:g}" for c in heat.columns]
    shown = policies[
        [
            "landmark",
            "model",
            "threshold_kind",
            "threshold",
            "policy",
            "n_items",
            "n_slow",
            "n_interventions",
            "minutes",
            "minutes_saved_vs_none",
            "eur",
            "thb",
            "precision",
            "recall",
            "alarms_per_day",
        ]
    ]
    lines = [
        "# Alarms: is a model alarm worth it on top of the worklist rules?",
        "",
        "Cost model (decision log D4-D7, Fahrenkrog-Petersen et al. 2022): an intervention costs"
        f" {base.alarm:g} staff minutes and prevents a slow outcome with probability"
        f" {base.effectiveness:g}; a slow item nobody chased costs {base.slow:g} minutes;"
        f" a false alarm costs {base.compensation:g} extra. Money: EUR 0.45 and THB 3 per"
        " minute (D4). One alarm per item per landmark.",
        "",
        '"Slow" = unpaid and not deleted on the category\'s P75 day (B4); P75 relearned on each'
        " fold's train. Items deleted before P75 have no label and are left out. Rules = worklist"
        " rule a or b (D1) first fired in a daily snapshot before the P75 day (rule d fires after"
        " P90, too late to prevent anything).",
        "",
        f"Models: the C6 selection ({', '.join(selected)}) and Kaplan-Meier for reference."
        f" Threshold tuned on fold {TUNE_FOLD} (items whose P75 day falls before T), result on"
        f" fold {REPORT_FOLD} (report only, B4; the C6 model selection also looked at fold"
        f" {REPORT_FOLD}, so these results may be slightly optimistic). The cost formula gives q* ="
        f" {analytic_threshold(base):.2f} if the probabilities are calibrated.",
        "",
        "## Tuned thresholds (fold 2)",
        "",
        markdown_table(thresholds),
        "",
        "## Policies on fold 3",
        "",
        markdown_table(shown),
        "",
        "## Does the model add value over the rules? (D7 check)",
        "",
        *[f"- {landmark}: {text}" for landmark, text in sign_holds(selected_grid).items()],
        "",
        'Minutes saved by "model + rules" over "rules only" on fold 3 (selected model,'
        f" {base.alarm:g}-minute check, no compensation, threshold = q* of each cell). Rows ="
        " slow cost / check cost:",
        "",
        markdown_table(heat.reset_index()),
        "",
        "## Break-even (D6)",
        "",
        'Smallest slow-cost / check-cost ratio from which "model + rules" beats "rules only"'
        " (effectiveness 0.5). In words: the model pays if one slow item costs at least this many"
        " times one check.",
        "",
        markdown_table(breakeven),
        "",
        "## Calibration on fold 3 (mean P(slow) vs observed slow share)",
        "",
        markdown_table(calib),
        "",
        "Full sensitivity grid (check minutes 5/10/20, compensation 0 or half a check):"
        " reports/alarms_sensitivity.parquet.",
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
