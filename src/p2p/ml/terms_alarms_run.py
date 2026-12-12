"""Alarm savings when items slow on contract terms cannot be fixed (decision E5).

Same fold-3 alarm sets, models and fold-2 tuned thresholds as alarms_run. Each item's vendor
gets its smoothed slow rate from labels known before the item's Create (as the model feature).
Run from the project root (after alarms_run):
    python -m p2p.ml.terms_alarms_run
Writes reports/terms_alarms.md and reports/terms_alarms.parquet.
"""

import logging
from pathlib import Path

import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml.alarms import REPORT_FOLD, CostParams, fold_alarm_sets
from p2p.ml.landmark_models import vendor_labels
from p2p.ml.signal_check import (
    FOLD_CUTOFFS,
    SLOW_PRIOR,
    VENDOR_SMOOTHING,
    events_before_split,
    slow_labels,
    vendor_slow_rate,
)
from p2p.ml.signal_check_run import markdown_table
from p2p.ml.terms_alarms import USUALLY_SLOW_CUTOFFS, terms_policy_rows
from p2p.ml.thresholds import learn_thresholds
from p2p.transform.run import EVENTS_PARQUET

REPORTS = Path("reports")
REPORT_MD = REPORTS / "terms_alarms.md"
TABLE = REPORTS / "terms_alarms.parquet"
SELECTION = REPORTS / "models_selection.parquet"
THRESHOLDS = REPORTS / "alarms_thresholds.parquet"
FIRST_HITS = Path("data/processed/marts/rule_first_hits.parquet")
CREATE = "Create Purchase Order Item"
BASE_CUTOFF = 0.5
TOP_VENDORS = 5

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    selection = pd.read_parquet(SELECTION)
    models = dict(zip(selection["landmark"], selection["model"], strict=True))
    tuned = pd.read_parquet(THRESHOLDS)
    first_hits = pd.read_parquet(FIRST_HITS)
    theta_by = {
        (str(landmark), str(model)): float(theta)
        for landmark, model, theta in zip(
            tuned["landmark"], tuned["model"], tuned["tuned_threshold"], strict=True
        )
    }

    cutoff = FOLD_CUTOFFS[REPORT_FOLD]
    thresholds, _ = learn_thresholds(events_before_split(events), cutoff)
    system = ~events["activity"].str.startswith("Vendor creates")
    label_end = events.loc[system, "timestamp"].max() + pd.Timedelta(seconds=1)
    labels = vendor_labels(events, slow_labels(events, thresholds, as_of=label_end))
    creates = (
        events.loc[events["activity"] == CREATE]
        .sort_values("timestamp", kind="stable")
        .drop_duplicates("case_id")
        .set_index("case_id")["timestamp"]
    )

    rows: list[dict[str, object]] = []
    mix: list[dict[str, object]] = []
    top: list[dict[str, object]] = []
    for alarm_set in fold_alarm_sets(events, REPORT_FOLD, models, first_hits):
        model = models[alarm_set.landmark]
        theta = theta_by[(alarm_set.landmark, model)]
        queries = pd.DataFrame(
            {
                "case_id": alarm_set.case_id.to_numpy(),
                "vendor": alarm_set.vendor.to_numpy(),
                "create_ts": alarm_set.case_id.map(creates).to_numpy(),
            }
        )
        rate = vendor_slow_rate(queries, labels, VENDOR_SMOOTHING, SLOW_PRIOR).to_numpy(dtype=float)
        for level in USUALLY_SLOW_CUTOFFS:
            usually_slow = rate >= level
            rows.extend(
                {**r, "usually_slow_cutoff": level}
                for r in terms_policy_rows(alarm_set, model, theta, usually_slow, CostParams())
            )
            slow = alarm_set.slow
            mix.append(
                {
                    "landmark": alarm_set.landmark,
                    "usually_slow_cutoff": level,
                    "n_items": len(slow),
                    "n_slow": int(slow.sum()),
                    "share_items_usually_slow_vendor": float(usually_slow.mean()),
                    "share_slow_from_usually_slow_vendor": float(usually_slow[slow].mean()),
                    "slow_rate_usually_slow_vendors": float(slow[usually_slow].mean())
                    if usually_slow.any()
                    else float("nan"),
                    "slow_rate_other_vendors": float(slow[~usually_slow].mean()),
                }
            )
        alarmed = (alarm_set.p_slow[model] > theta) | alarm_set.rule_hit
        if alarmed.any():
            counts = alarm_set.vendor[alarmed].value_counts().head(TOP_VENDORS)
            top.extend(
                {
                    "landmark": alarm_set.landmark,
                    "vendor": vendor,
                    "share_of_alarms": n / int(alarmed.sum()),
                    "vendor_slow_rate_mean": float(
                        rate[alarmed & (alarm_set.vendor == vendor).to_numpy()].mean()
                    ),
                }
                for vendor, n in counts.items()
            )
        log.info("%s done", alarm_set.landmark)

    table = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    table.to_parquet(TABLE, index=False)
    base = table.loc[table["usually_slow_cutoff"] == BASE_CUTOFF].drop(
        columns="usually_slow_cutoff"
    )
    sensitivity = table.loc[
        table["policy"] != "rules only",
        ["landmark", "usually_slow_cutoff", "slow_counted", "policy", "minutes_saved_vs_none"],
    ]
    cutoffs = ", ".join(map(str, USUALLY_SLOW_CUTOFFS))
    lines = [
        "# Alarms when slowness is the vendor's contract terms (E5)",
        "",
        "Fold-3 alarm sets, selected models and fold-2 tuned thresholds as in `alarms.md`; "
        "D5-D7 base costs (alarm 10 min, slow item 30 min, a check fixes half). A vendor is "
        "**usually slow** when its smoothed slow rate from labels known before the item's "
        f"Create is at least {BASE_CUTOFF} (sensitivity: {cutoffs}). "
        "E5 counts a slow item as fixable only when its vendor is not usually slow: paying "
        "before terms is not an AP goal, so a check cannot help there.",
        "",
        "## Where the slow items are",
        "",
        markdown_table(pd.DataFrame(mix)),
        "",
        f"## Minutes saved over no alarms (cutoff {BASE_CUTOFF})",
        "",
        markdown_table(base),
        "",
        f"## Vendors that get the most alarms (model + rules; top {TOP_VENDORS})",
        "",
        markdown_table(pd.DataFrame(top)),
        "",
        "## Sensitivity to the cutoff",
        "",
        markdown_table(sensitivity.reset_index(drop=True)),
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", REPORT_MD)


if __name__ == "__main__":
    main()
