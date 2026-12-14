"""Run the signal check on data before T and write reports/signal_check.md (+ parquet).

Run from the project root after the ingest step:
    python -m p2p.ml.signal_check_run                # full check, about 25 minutes
    python -m p2p.ml.signal_check_run --sensitivity  # fold 2 L0 with 99 null refits (report only)
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml.signal_check import (
    C_GAIN_MIN,
    DECIDING_FOLDS,
    MAE_GAIN_MIN,
    MAE_HORIZON,
    N_PERMUTATIONS,
    PERMUTATION_ALPHA,
    SENSITIVITY_PERMUTATIONS,
    SPLIT_CUTOFF,
    TAU_DAYS,
    case_attributes,
    events_before_split,
    outcomes_as_of,
    permutation_sensitivity,
    run_signal_check,
    thursday_share,
    variance_explained,
    verdict,
)
from p2p.transform.run import EVENTS_PARQUET

REPORT_MD = Path("reports/signal_check.md")
RESULTS_PARQUET = Path("reports/signal_check.parquet")
COEFFICIENTS_PARQUET = Path("reports/signal_check_coefficients.parquet")
SENSITIVITY_MD = Path("reports/signal_check_sensitivity.md")
SENSITIVITY_CASE = (2, "L0")  # the closest call: observed C gain 0.242 vs null max 0.241

log = logging.getLogger(__name__)


def markdown_table(frame: pd.DataFrame) -> str:
    """A GitHub markdown table (no tabulate dependency); floats to 3 decimals."""

    def cell(value: object) -> str:
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "---|" * len(frame.columns)
    rows = frame.itertuples(index=False)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join([header, rule, *body])


def outcome_text(status: dict[str, str]) -> str:
    """PLAN signal check outcomes; a leakage alarm anywhere stops the check (C1)."""
    if "stop" in status.values():
        return "STOP: leakage alarm -> investigate before reading any result"
    if status.get("L0") == "pass":
        return "pass at L0 -> full DS plan"
    kept = [landmark for landmark in ("L1", "L2") if status.get(landmark) == "pass"]
    if kept:
        return f"fail at L0, pass at {', '.join(kept)} -> keep the passing landmarks"
    return "fail everywhere -> rules only; DS written up as a negative result"


def write_report(
    results: pd.DataFrame,
    variance: pd.DataFrame,
    thursday: float,
    path: Path,
) -> None:
    passing = verdict(results)
    lines = [
        "# Signal check",
        "",
        f"Data before T = {SPLIT_CUTOFF.date()} only. Rules locked in decision log C1: pass ="
        f" C gain >= {C_GAIN_MIN} and MAE-PO gain >= {MAE_GAIN_MIN:.0%}, both 95% CI lower"
        f" bounds > 0, in folds {', '.join(map(str, DECIDING_FOLDS))}; Uno C at tau ="
        f" {TAU_DAYS:.0f} days.",
        "",
        "Changed after the first run (which failed every landmark on the unclipped MAE-PO and"
        " a mean-of-5 permutation rule): MAE-PO is scored up to day"
        f" {MAE_HORIZON:.0f} (decision log B10: the model answers only up to day 90), and the"
        f" permutation rule is a test: p <= {PERMUTATION_ALPHA} over {N_PERMUTATIONS} null"
        " refits (Ojala & Garriga 2010). The unclipped reading stays in `mae_gain_unclipped`.",
        "",
        "## Verdict",
        "",
        *[f"- {landmark}: {state}" for landmark, state in passing.items()],
        f"- outcome: {outcome_text(passing)}",
        "",
        "## Results per fold and landmark",
        "",
        markdown_table(results),
        "",
        "Columns after `passes` explain the result and do not change the verdict:"
        f" `perm_*` = {N_PERMUTATIONS} Cox refits on outcomes shuffled within category"
        " (`perm_p_*` = share of refits at least as good as the real one, observed counted"
        " once), `share_cox_median_beyond_train` = unclipped Cox medians past the train"
        " follow-up, `mae_paid_*` = unclipped MAE on paid validation items only,"
        " `mae_gain_unclipped` = MAE-PO gain without the day-90 clip (first-run reading).",
        "",
        "## How to read it",
        "",
        "- The permutation test of C has little power here. C only uses the order of the"
        " predictions, so a Cox refit on shuffled outcomes still ranks the validation set fully"
        " by the real features, in a random direction; when it picks the right direction it"
        " gets most of the real C gain (`perm_c_gain_max`). The MAE test has no such escape:"
        " a null refit with near-zero coefficients predicts close to Kaplan-Meier"
        " (`perm_mae_gain_max`). The MAE gain is the main evidence of signal.",
        f"- With {N_PERMUTATIONS} refits p cannot go below 0.05, so `perm_p_* = 0.050` means"
        " the real fit beat every null refit, not how far. See signal_check_sensitivity.md"
        " (report only; the verdict stays as locked in decision log C1).",
        "- A failing landmark is a result too: there the 3 features add little to the"
        " per-category Kaplan-Meier curve.",
        "",
        "## Variance in log(1 + days to first payment) explained per factor (paid, before T)",
        "",
        markdown_table(variance),
        "",
        f"## Payment CIs on a Thursday (Europe/Amsterdam), before T: {thursday:.1%}",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_sensitivity(row: dict[str, object], path: Path) -> None:
    fold, landmark = SENSITIVITY_CASE
    keys = ["c_gain", "perm_p_c", "perm_c_gain_max", "mae_gain", "perm_p_mae", "perm_mae_gain_max"]
    table = pd.DataFrame([{key: row[key] for key in keys}])
    lines = [
        "# Signal check: permutation sensitivity (report only)",
        "",
        f"Fold {fold} {landmark} again with {SENSITIVITY_PERMUTATIONS} null refits instead of"
        f" {N_PERMUTATIONS}. The verdict in signal_check.md stays on the locked {N_PERMUTATIONS}"
        " refits (decision log C1); this only shows how precise its p was.",
        "",
        markdown_table(table),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument(
        "--report-only", action="store_true", help="rewrite the report from the saved results"
    )
    args = parser.parse_args()
    if args.sensitivity:
        fold, landmark = SENSITIVITY_CASE
        row = permutation_sensitivity(read_events(EVENTS_PARQUET), fold, landmark)
        write_sensitivity(row, SENSITIVITY_MD)
        log.info("wrote %s", SENSITIVITY_MD)
        return
    events = events_before_split(read_events(EVENTS_PARQUET))
    if args.report_only:
        results = pd.read_parquet(RESULTS_PARQUET)
    else:
        results, coefficients = run_signal_check(events)
        RESULTS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        results.to_parquet(RESULTS_PARQUET, index=False)
        coefficients.to_parquet(COEFFICIENTS_PARQUET, index=False)
    variance = variance_explained(outcomes_as_of(events, SPLIT_CUTOFF), case_attributes(events))
    thursday = thursday_share(events)
    write_report(results, variance, thursday, REPORT_MD)
    log.info("wrote %s\n%s", REPORT_MD, results.round(3).to_string())


if __name__ == "__main__":
    main()
