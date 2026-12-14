"""Value-weighted costs, the decision map and the vendor view on fold 3 (policy_extras.py).

Needs reports/models_selection.parquet and data/processed/marts/rule_first_hits.parquet.
Run from the project root:
    python -m p2p.ml.policy_extras_run
Writes reports/policy_extras.md and reports/policy_extras_*.parquet.
"""

import logging
from pathlib import Path

import pandas as pd

from p2p.ingest.xes import read_events
from p2p.ml.alarms import REPORT_FOLD, CostParams, fold_alarm_sets
from p2p.ml.policy_extras import (
    DISCOUNT_RATES,
    MAP_COLUMNS,
    VALUE_COLUMNS,
    decision_map,
    rules_pay_from,
    stage_durations,
    top_vendors,
    value_scenarios,
    vendor_concentration,
    vendor_persistence,
)
from p2p.ml.signal_check import FOLD_CUTOFFS, THREE_WAY, events_before_split, slow_labels
from p2p.ml.signal_check_run import markdown_table
from p2p.ml.thresholds import learn_thresholds
from p2p.transform.run import EVENTS_PARQUET

REPORTS = Path("reports")
REPORT_MD = REPORTS / "policy_extras.md"
SELECTION = REPORTS / "models_selection.parquet"
FIRST_HITS = Path("data/processed/marts/rule_first_hits.parquet")
VALUE = REPORTS / "policy_extras_value.parquet"
MAP = REPORTS / "policy_extras_map.parquet"
CONCENTRATION = REPORTS / "policy_extras_vendor_concentration.parquet"
PERSISTENCE = REPORTS / "policy_extras_vendor_persistence.parquet"
STAGES = REPORTS / "policy_extras_stages.parquet"

log = logging.getLogger(__name__)


def slow_before_cutoff(events: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Series:
    """vendor -> slow 3-way items whose label was known before `cutoff`."""
    before_t = events_before_split(events)
    thresholds, _ = learn_thresholds(before_t, cutoff)
    labels = slow_labels(before_t, thresholds, as_of=cutoff)
    items = before_t[["case_id", "vendor", "item_category"]].drop_duplicates("case_id")
    known = labels.merge(items, on="case_id", how="inner", validate="one_to_one")
    slow = known.loc[known["item_category"].isin(THREE_WAY) & (known["label"] == 1.0)]
    return slow.groupby("vendor")["case_id"].size()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    selection = pd.read_parquet(SELECTION)
    models = dict(zip(selection["landmark"], selection["model"], strict=True))
    first_hits = pd.read_parquet(FIRST_HITS)
    base = CostParams()
    sets = fold_alarm_sets(events, REPORT_FOLD, models, first_hits)
    value_rows: list[dict[str, object]] = []
    map_rows: list[dict[str, object]] = []
    rules_from: list[dict[str, object]] = []
    for alarm_set in sets:
        model = models[alarm_set.landmark]
        value_rows.extend(value_scenarios(alarm_set, model, base))
        map_rows.extend(decision_map(alarm_set, model))
        rules_from.append(
            {
                "landmark": alarm_set.landmark,
                "rules_precision": float(alarm_set.slow[alarm_set.rule_hit].mean()),
                "rules_pay_from_slow_minutes": rules_pay_from(alarm_set, base),
            }
        )
    value = pd.DataFrame(value_rows, columns=VALUE_COLUMNS)
    grid = pd.DataFrame(map_rows, columns=MAP_COLUMNS)
    # vendors: L0 holds every eligible item once, at its Create
    l0 = next(s for s in sets if s.landmark == "L0")
    concentration = vendor_concentration(l0.vendor, l0.slow)
    creates = events.loc[events["activity"] == "Create Purchase Order Item"]
    area = creates.drop_duplicates("case_id").set_index("case_id")["spend_area"].fillna("")
    leaders = top_vendors(l0.vendor, l0.slow, l0.case_id.map(area).fillna(""))
    before = slow_before_cutoff(events, FOLD_CUTOFFS[REPORT_FOLD])
    persistence = vendor_persistence(before, l0.vendor, l0.slow, base)
    stages = stage_durations(events, l0.case_id)
    REPORTS.mkdir(parents=True, exist_ok=True)
    value.to_parquet(VALUE, index=False)
    grid.to_parquet(MAP, index=False)
    concentration.to_parquet(CONCENTRATION, index=False)
    persistence.to_parquet(PERSISTENCE, index=False)
    stages.to_parquet(STAGES, index=False)
    write_report(
        value,
        grid,
        pd.DataFrame(rules_from),
        concentration,
        persistence,
        stages,
        leaders,
        models,
        n_vendors=int(l0.vendor.nunique()),
        n_slow=int(l0.slow.sum()),
    )
    log.info("wrote %s", REPORT_MD)


def write_report(
    value: pd.DataFrame,
    grid: pd.DataFrame,
    rules_from: pd.DataFrame,
    concentration: pd.DataFrame,
    persistence: pd.DataFrame,
    stages: pd.DataFrame,
    leaders: pd.DataFrame,
    models: dict[str, str],
    n_vendors: int,
    n_slow: int,
) -> None:
    base = CostParams()
    chosen = ", ".join(f"{k}: {v}" for k, v in models.items())
    base_map = grid.loc[(grid["check_minutes"] == base.alarm)].pivot_table(
        index=["landmark", "slow_minutes"],
        columns="effectiveness",
        values="best_policy",
        aggfunc="first",
    )
    base_map.columns = [f"eff {e:g}" for e in base_map.columns]
    lines = [
        "# Alarm costs: what the decision depends on, and where the slow items are",
        "",
        "Fold 3 items (report only, B4), the C6 models"
        f" ({chosen}), the same eligible items and rule hits as reports/alarms.md.",
        "",
        "## 1. Cost inputs the business has to supply",
        "",
        "Every number below is an assumption until someone in purchasing or accounts payable"
        " gives a real value. The tables show which answers change the decision.",
        "",
        f"- Minutes for one check of an item (base {base.alarm:g}, D5).",
        f"- Cost of one slow item in minutes (base {base.slow:g}, D6), and whether part of it"
        " grows with the item's value (late fee, lost early-payment discount).",
        f"- Share of slow outcomes a check prevents (base {base.effectiveness:g}, D7).",
        "- Extra cost of checking an item that was going to be on time (base 0).",
        "",
        "### Rules alone pay from this slow cost (check 10 min, effectiveness 0.5)",
        "",
        markdown_table(rules_from),
        "",
        "### Cheapest policy per slow cost (check 10 minutes)",
        "",
        "Model threshold = q* of each cell; ties go to the simpler policy.",
        "",
        markdown_table(base_map.reset_index()),
        "",
        "Full map (check 5/10/20 minutes): reports/policy_extras_map.parquet.",
        "",
        "## 2. Value-weighted slow cost",
        "",
        "Scenario: a slow item also loses `rate` of its value (rates"
        f" {', '.join(f'{r:.1%}' for r in DISCOUNT_RATES)}; replace them with the real payment"
        " terms). The value-aware policy alarms item i when P(slow) > (a + c) / (e S_i + c), so"
        " expensive items are checked at a lower probability. Every policy is priced with the"
        " value-weighted cost. `saving_vs_rules` in minutes.",
        "",
        markdown_table(value),
        "",
        "## 3. Vendors",
        "",
        f"{n_slow} slow items from {n_vendors} vendors (L0, fold 3).",
        "",
        "### Concentration in the same period (descriptive: vendors ranked on fold 3 itself)",
        "",
        markdown_table(concentration),
        "",
        "### The five vendors with the most slow items (their usual spend area, own slow share)",
        "",
        markdown_table(leaders),
        "",
        "### Do the slowest vendors stay slow? (ranked before the fold cutoff, counted after)",
        "",
        "`breakeven_minutes_per_vendor` = e * S * slow items after / k: one action for a"
        " vendor's items (a review of its payment terms or of how its invoices are handled)"
        " pays if it costs less than this per vendor, assuming it prevents the same share of"
        " slow items as an item check.",
        "",
        markdown_table(persistence),
        "",
        "### Where the time goes (median days per stage, fold-3 items, largest spend areas)",
        "",
        "Read this before choosing the action. If the slow vendors lose their time between"
        " the invoice receipt and the payment, the delay sits inside the company (payment"
        " terms, invoice blocks, payment runs), and talking to the vendor will not help. The"
        " log has no due dates, so long contractual terms cannot be told apart from a slow"
        " process: ask accounts payable.",
        "",
        markdown_table(stages),
        "",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
