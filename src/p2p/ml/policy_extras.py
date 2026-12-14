"""What the alarm decision depends on, and where the slow items sit (follow-up of alarms.py).

1. Value-weighted cost. The base case (D5-D7) gives every slow item the same cost. A scenario
   adds a share of the item's value (for example a lost early-payment discount):
   slow cost_i = base slow minutes + rate * value_i / EUR per minute. With a per-item cost the
   cost-optimal rule alarms when q_i > (a + c) / (e S_i + c): high-value items are checked at a
   lower probability. The rates are scenarios for the user to replace with real terms.
2. Decision map. Which policy (none / rules only / model + rules at q*) is cheapest for each
   slow cost, check cost and effectiveness: the values the business has to supply.
3. Vendors. How concentrated the slow items are, and whether the vendors that were slowest
   before the fold cutoff are still the slowest after it (a vendor-level action needs that).
"""

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ml.alarms import EUR_PER_MINUTE, AlarmSet, CostParams, analytic_threshold
from p2p.transform.cases import SPLIT_CUTOFF, build_cases

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

DISCOUNT_RATES = (0.0, 0.005, 0.01, 0.02)  # scenario: share of item value lost when slow
MAP_SLOW_MINUTES = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, 300.0)
MAP_CHECK_MINUTES = (5.0, 10.0, 20.0)
MAP_EFFECTIVENESS = (0.25, 0.5, 0.75)
VENDOR_TOP = (5, 10, 20, 50, 100)
POLICIES = ("none", "rules only", "model + rules")


def item_slow_minutes(base_slow: float, value_eur: FloatArray, rate: float) -> FloatArray:
    """Per-item cost of a slow outcome in minutes: the base cost plus `rate` of the value."""
    return base_slow + rate * np.clip(value_eur, 0.0, None) / EUR_PER_MINUTE


def item_policy_cost(
    slow: BoolArray, intervene: BoolArray, params: CostParams, slow_minutes: FloatArray
) -> float:
    """policy_cost with one slow cost per item (params.slow is not used)."""
    chased = params.alarm + np.where(
        slow, (1.0 - params.effectiveness) * slow_minutes, params.compensation
    )
    left = np.where(slow, slow_minutes, 0.0)
    return float(np.where(intervene, chased, left).sum())


def item_thresholds(params: CostParams, slow_minutes: FloatArray) -> FloatArray:
    """q*_i = (a + c) / (e S_i + c): the cost-optimal threshold of each item."""
    return (params.alarm + params.compensation) / (
        params.effectiveness * slow_minutes + params.compensation
    )


VALUE_COLUMNS = [
    "landmark",
    "model",
    "rate",
    "policy",
    "n_interventions",
    "n_slow_caught",
    "value_caught_eur",
    "minutes",
    "eur",
    "saving_vs_rules",
]


def value_scenarios(alarm_set: AlarmSet, model: str, params: CostParams) -> list[dict[str, object]]:
    """Per discount rate: the flat-cost policies and the value-aware one, all priced with the
    value-weighted cost (what the business would actually pay under that scenario)."""
    p = alarm_set.p_slow[model]
    slow, rules = alarm_set.slow, alarm_set.rule_hit
    rows: list[dict[str, object]] = []
    for rate in DISCOUNT_RATES:
        cost = item_slow_minutes(params.slow, alarm_set.value_eur, rate)
        policies = {
            "rules only": rules,
            "model + rules (flat q*)": (p > analytic_threshold(params)) | rules,
            "model + rules (value-aware q*)": (p > item_thresholds(params, cost)) | rules,
        }
        rules_minutes = item_policy_cost(slow, rules, params, cost)
        for name, intervene in policies.items():
            minutes = item_policy_cost(slow, intervene, params, cost)
            caught = intervene & slow
            rows.append(
                {
                    "landmark": alarm_set.landmark,
                    "model": model,
                    "rate": rate,
                    "policy": name,
                    "n_interventions": int(intervene.sum()),
                    "n_slow_caught": int(caught.sum()),
                    "value_caught_eur": float(alarm_set.value_eur[caught].sum()),
                    "minutes": minutes,
                    "eur": minutes * EUR_PER_MINUTE,
                    "saving_vs_rules": rules_minutes - minutes,
                }
            )
    return rows


MAP_COLUMNS = [
    "landmark",
    "model",
    "check_minutes",
    "slow_minutes",
    "effectiveness",
    "best_policy",
    *[f"minutes_{name}" for name in POLICIES],
]


def decision_map(alarm_set: AlarmSet, model: str) -> list[dict[str, object]]:
    """Cheapest of none / rules only / model + rules (threshold q* of the cell) per cell."""
    p = alarm_set.p_slow[model]
    slow, rules = alarm_set.slow, alarm_set.rule_hit
    rows: list[dict[str, object]] = []
    for check in MAP_CHECK_MINUTES:
        for slow_minutes in MAP_SLOW_MINUTES:
            for effectiveness in MAP_EFFECTIVENESS:
                params = CostParams(check, slow_minutes, effectiveness, 0.0)
                cost = np.full(len(p), slow_minutes)
                q = analytic_threshold(params)
                intervene = {
                    "none": np.zeros(len(p), dtype=bool),
                    "rules only": rules,
                    "model + rules": (p > q) | rules,
                }
                minutes = {
                    name: item_policy_cost(slow, intervene[name], params, cost) for name in POLICIES
                }
                # ties go to the simpler policy (POLICIES is ordered simplest first)
                best = min(POLICIES, key=lambda name: (minutes[name], POLICIES.index(name)))
                rows.append(
                    {
                        "landmark": alarm_set.landmark,
                        "model": model,
                        "check_minutes": check,
                        "slow_minutes": slow_minutes,
                        "effectiveness": effectiveness,
                        "best_policy": best,
                        **{f"minutes_{name}": minutes[name] for name in POLICIES},
                    }
                )
    return rows


def rules_pay_from(alarm_set: AlarmSet, params: CostParams) -> float:
    """Slow cost (minutes) from which "rules only" beats doing nothing. Each rule hit saves
    precision * e * S and costs a + (1 - precision) * c, so S > (a + (1 - p) c) / (p e).
    inf = the rules never fire or never hit a slow item."""
    fired = alarm_set.rule_hit
    if not fired.any():
        return float("inf")
    precision = float(alarm_set.slow[fired].mean())
    if precision == 0.0:
        return float("inf")
    return (params.alarm + (1.0 - precision) * params.compensation) / (
        precision * params.effectiveness
    )


CONCENTRATION_COLUMNS = ["vendors", "share_of_vendors", "items", "slow_items", "share_of_slow"]


def vendor_concentration(vendor: pd.Series, slow: BoolArray) -> pd.DataFrame:
    """Top-k vendors by slow items in the same set: how much of all slow items they hold."""
    frame = pd.DataFrame({"vendor": vendor.to_numpy(), "slow": slow.astype(int)})
    per_vendor = (
        frame.groupby("vendor")
        .agg(items=("slow", "size"), slow_items=("slow", "sum"))
        .sort_values(["slow_items", "items"], ascending=False)
    )
    total_slow = max(int(per_vendor["slow_items"].sum()), 1)
    rows: list[dict[str, object]] = []
    for k in VENDOR_TOP:
        top = per_vendor.head(k)
        rows.append(
            {
                "vendors": len(top),
                "share_of_vendors": len(top) / len(per_vendor),
                "items": int(top["items"].sum()),
                "slow_items": int(top["slow_items"].sum()),
                "share_of_slow": int(top["slow_items"].sum()) / total_slow,
            }
        )
    return pd.DataFrame(rows, columns=CONCENTRATION_COLUMNS)


TOP_VENDOR_COLUMNS = ["vendor", "spend_area", "items", "slow_items", "slow_share"]


def _most_common(values: pd.Series) -> str:
    return str(values.mode().iloc[0])


def top_vendors(
    vendor: pd.Series, slow: BoolArray, spend_area: pd.Series, k: int = 5
) -> pd.DataFrame:
    """The k vendors with the most slow items: their usual spend area and own slow share, the
    evidence for "four are Packaging" and "two are slow on 9 in 10"."""
    frame = pd.DataFrame(
        {"vendor": vendor.to_numpy(), "slow": slow.astype(int), "area": spend_area.to_numpy()}
    )
    per_vendor = frame.groupby("vendor").agg(
        spend_area=("area", _most_common),
        items=("slow", "size"),
        slow_items=("slow", "sum"),
    )
    per_vendor["slow_share"] = per_vendor["slow_items"] / per_vendor["items"]
    top = per_vendor.sort_values(["slow_items", "items"], ascending=False).head(k)
    return top.reset_index()[TOP_VENDOR_COLUMNS]


PERSISTENCE_COLUMNS = [
    "top_k_before",
    "vendors_active_after",
    "items_after",
    "slow_items_after",
    "share_of_slow_after",
    "slow_share_after",
    "breakeven_minutes_per_vendor",
]


def vendor_persistence(
    slow_before: pd.Series, vendor: pd.Series, slow: BoolArray, params: CostParams
) -> pd.DataFrame:
    """Rank vendors by slow items known before the cutoff (`slow_before`: vendor -> count),
    then see what the top-k hold after it. A vendor-level action that prevents
    `effectiveness` of a vendor's slow items pays if it costs less than
    e * S * (slow items after) / k minutes per vendor."""
    ranked = slow_before.sort_values(ascending=False, kind="stable")
    frame = pd.DataFrame({"vendor": vendor.to_numpy(), "slow": slow.astype(bool)})
    total_slow = max(int(frame["slow"].sum()), 1)
    rows: list[dict[str, object]] = []
    for k in VENDOR_TOP:
        chosen = set(ranked.head(k).index)
        part = frame.loc[frame["vendor"].isin(chosen)]
        slow_after = int(part["slow"].sum())
        rows.append(
            {
                "top_k_before": k,
                "vendors_active_after": int(part["vendor"].nunique()),
                "items_after": len(part),
                "slow_items_after": slow_after,
                "share_of_slow_after": slow_after / total_slow,
                "slow_share_after": slow_after / len(part) if len(part) else float("nan"),
                "breakeven_minutes_per_vendor": params.effectiveness * params.slow * slow_after / k,
            }
        )
    return pd.DataFrame(rows, columns=PERSISTENCE_COLUMNS)


PAYMENT = "payment"  # the first Clear Invoice that is a payment (D-B11), from sql/02_cases.sql
STAGES = (
    ("create_to_gr", "Create Purchase Order Item", "Record Goods Receipt"),
    ("gr_to_ir", "Record Goods Receipt", "Record Invoice Receipt"),
    ("ir_to_payment", "Record Invoice Receipt", PAYMENT),
)
TOP_SPEND_AREAS = 6


def first_payments(events: pd.DataFrame) -> pd.Series:
    """Per case, the time of the first Clear Invoice that is a payment: a CI that only clears a
    reversed (cancelled) invoice is not one (D-B11). Read from the case SQL, not re-derived."""
    with duckdb.connect() as con:
        build_cases(con, events.reset_index(drop=True), SPLIT_CUTOFF)
        paid = con.execute(
            "SELECT case_id, MIN(event_ts) AS paid_ts FROM core_events "
            "WHERE is_payment GROUP BY case_id"
        ).df()
    return paid.set_index("case_id")["paid_ts"]


def stage_durations(events: pd.DataFrame, case_ids: pd.Series) -> pd.DataFrame:
    """Median days of each stage (first event to first event, items that reached both, so
    unpaid items are left out of the payment stage) per spend area of the first Create, for the
    largest spend areas among `case_ids`. Shows where the time goes before choosing a
    vendor-level or an internal fix."""
    chosen = events.loc[events["case_id"].isin(set(case_ids))]
    first = (chosen.groupby(["case_id", "activity"])["timestamp"].min().reset_index()).pivot_table(
        index="case_id", columns="activity", values="timestamp", aggfunc="first"
    )
    first[PAYMENT] = first_payments(chosen).reindex(first.index)
    creates = chosen.loc[chosen["activity"] == "Create Purchase Order Item"]
    area = (
        creates.sort_values(["timestamp", "event_seq"])
        .drop_duplicates("case_id")
        .set_index("case_id")["spend_area"]
        .fillna("")
        .astype(str)
    )
    frame = pd.DataFrame({"spend_area": area})
    for name, start, end in STAGES:
        if start in first.columns and end in first.columns:
            days = (first[end] - first[start]).dt.total_seconds() / 86400.0
            frame[name] = days.where(days >= 0)
        else:
            frame[name] = np.nan
    largest = frame["spend_area"].value_counts().head(TOP_SPEND_AREAS).index
    frame = frame.loc[frame["spend_area"].isin(largest)]
    table = frame.groupby("spend_area").agg(
        items=("spend_area", "size"), **{name: (name, "median") for name, _, _ in STAGES}
    )
    return table.sort_values("items", ascending=False).reset_index()
