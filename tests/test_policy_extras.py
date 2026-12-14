"""Value-weighted cost, decision map and vendor tables (p2p.ml.policy_extras)."""

import numpy as np
import pandas as pd
import pytest

from p2p.ml import alarms as al
from p2p.ml import policy_extras as px


def _set(
    p: list[float],
    slow: list[bool],
    rule: list[bool],
    value: list[float] | None = None,
    vendor: list[str] | None = None,
) -> al.AlarmSet:
    n = len(p)
    return al.AlarmSet(
        fold=3,
        landmark="L0",
        case_id=pd.Series([f"{i}_1" for i in range(n)]),
        p_slow={"cox": np.array(p, dtype=float)},
        slow=np.array(slow, dtype=bool),
        rule_hit=np.array(rule, dtype=bool),
        landmark_ts=pd.Series(pd.date_range("2018-08-01", periods=n, freq="D", tz="UTC")),
        vendor=pd.Series(vendor if vendor is not None else ["v"] * n),
        value_eur=np.array(value if value is not None else [0.0] * n, dtype=float),
    )


def test_item_cost_with_one_slow_cost_is_the_flat_cost() -> None:
    rng = np.random.default_rng(0)
    slow, intervene = rng.random(50) < 0.3, rng.random(50) < 0.4
    params = al.CostParams()
    flat = al.policy_cost(slow, intervene, params)
    per_item = px.item_policy_cost(slow, intervene, params, np.full(50, params.slow))
    assert per_item == pytest.approx(flat)


def test_value_adds_minutes_at_the_wage() -> None:
    minutes = px.item_slow_minutes(30.0, np.array([0.0, 900.0, -5.0]), 0.01)
    # 1% of 900 EUR = 9 EUR = 20 minutes at 0.45 EUR/minute; a negative value adds nothing
    assert minutes.tolist() == pytest.approx([30.0, 50.0, 30.0])


def test_expensive_items_get_a_lower_threshold() -> None:
    params = al.CostParams()
    q = px.item_thresholds(params, np.array([30.0, 300.0]))
    assert q[0] == pytest.approx(al.analytic_threshold(params))
    assert q[1] == pytest.approx(10.0 / 150.0)


def test_value_aware_equals_flat_without_a_value_share() -> None:
    alarm_set = _set([0.5, 0.7, 0.9], [False, True, True], [False] * 3, value=[1e6, 0, 0])
    rows = pd.DataFrame(px.value_scenarios(alarm_set, "cox", al.CostParams()))
    at_zero = rows.loc[rows["rate"] == 0.0].set_index("policy")
    assert (
        at_zero.loc["model + rules (value-aware q*)", "minutes"]
        == at_zero.loc["model + rules (flat q*)", "minutes"]
    )
    # with a value share the 1M EUR item (P = 0.5 < 0.67) is checked too
    at_one = rows.loc[rows["rate"] == 0.01].set_index("policy")
    assert at_one.loc["model + rules (value-aware q*)", "n_interventions"] == 3
    assert at_one.loc["model + rules (flat q*)", "n_interventions"] == 2


def test_decision_map_follows_the_cost() -> None:
    # a perfect model: P = 1 for slow items, 0 otherwise; rules never fire
    slow = [True, False, True, False]
    alarm_set = _set([1.0, 0.0, 1.0, 0.0], slow, [False] * 4)
    grid = pd.DataFrame(px.decision_map(alarm_set, "cox"))
    cell = grid.set_index(["check_minutes", "slow_minutes", "effectiveness"])["best_policy"]
    assert cell[(10.0, 300.0, 0.5)] == "model + rules"
    # e * S = 5 < 10 minutes per check: q* > 1, nothing is worth checking; tie -> "none"
    assert cell[(10.0, 10.0, 0.5)] == "none"


def test_rules_pay_from_by_hand() -> None:
    alarm_set = _set([0.0] * 4, [True, False, False, False], [True] * 4)
    # precision 0.25: 0.25 * 0.5 * S > 10  ->  S > 80 minutes
    assert px.rules_pay_from(alarm_set, al.CostParams()) == pytest.approx(80.0)
    assert px.rules_pay_from(_set([0.0], [True], [False]), al.CostParams()) == float("inf")


def test_vendor_concentration_ranks_by_slow_items() -> None:
    vendor = pd.Series(["a", "a", "a", "b", "b", "c"])
    slow = np.array([True, True, False, True, False, False])
    table = px.vendor_concentration(vendor, slow)
    first = table.iloc[0]  # top 5 = all three vendors
    assert first["vendors"] == 3
    assert first["share_of_slow"] == pytest.approx(1.0)
    assert first["items"] == 6


def test_vendor_persistence_uses_the_ranking_before_the_cutoff() -> None:
    before = pd.Series({"old_slow": 50, "x": 1})
    vendor = pd.Series(["old_slow", "old_slow", "new_slow", "new_slow", "new_slow"])
    slow = np.array([False, True, True, True, True])
    table = px.vendor_persistence(before, vendor, slow, al.CostParams())
    top = table.iloc[0]  # top 5 before = old_slow and x; only old_slow is active after
    assert top["vendors_active_after"] == 1
    assert top["slow_items_after"] == 1
    assert top["share_of_slow_after"] == pytest.approx(0.25)
    assert top["breakeven_minutes_per_vendor"] == pytest.approx(0.5 * 30.0 * 1 / 5)


def test_stage_durations_by_spend_area() -> None:
    rows = [
        ("a", "Create Purchase Order Item", "2018-01-01", "Packaging"),
        ("a", "Record Goods Receipt", "2018-01-11", "Packaging"),
        ("a", "Record Invoice Receipt", "2018-01-13", "Packaging"),
        ("a", "Clear Invoice", "2018-03-14", "Packaging"),
        ("b", "Create Purchase Order Item", "2018-01-01", "Sales"),
        ("b", "Record Goods Receipt", "2018-01-03", "Sales"),
        ("c", "Create Purchase Order Item", "2018-01-01", "Sales"),  # not in case_ids
        ("c", "Record Goods Receipt", "2018-02-01", "Sales"),
        # d: the first CI clears a cancelled invoice (D-B11), the payment comes 80 days after IR
        ("d", "Create Purchase Order Item", "2018-01-01", "Packaging"),
        ("d", "Record Goods Receipt", "2018-01-11", "Packaging"),
        ("d", "Record Invoice Receipt", "2018-01-13", "Packaging"),
        ("d", "Cancel Invoice Receipt", "2018-01-20", "Packaging"),
        ("d", "Clear Invoice", "2018-01-21", "Packaging"),
        ("d", "Record Invoice Receipt", "2018-02-01", "Packaging"),
        ("d", "Clear Invoice", "2018-04-03", "Packaging"),
    ]
    events = pd.DataFrame(rows, columns=["case_id", "activity", "timestamp", "spend_area"])
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    events["event_seq"] = np.arange(len(events))
    events["purchasing_document"] = events["case_id"]
    events["item_category"] = "3-way match, invoice before GR"
    events["item_type"] = "Standard"
    events["vendor"] = "v1"
    events["document_type"] = "Standard PO"
    events["company"] = "c1"
    events["resource"] = "r"
    events["net_worth_eur"] = 100.0
    table = px.stage_durations(events, pd.Series(["a", "b", "d"])).set_index("spend_area")
    assert table.loc["Packaging", "create_to_gr"] == pytest.approx(10.0)
    # a: 60 days; d: 80 days from its first IR, not 8 to the reversal clearing
    assert table.loc["Packaging", "ir_to_payment"] == pytest.approx(70.0)
    assert table.loc["Sales", "create_to_gr"] == pytest.approx(2.0)  # c is left out
    assert np.isnan(table.loc["Sales", "gr_to_ir"])


def test_top_vendors_show_area_and_own_slow_share() -> None:
    vendor = pd.Series(["a", "a", "a", "b", "b", "c"])
    slow = np.array([True, True, False, True, False, False])
    area = pd.Series(["Packaging", "Packaging", "Sales", "Sales", "Sales", "Sales"])
    table = px.top_vendors(vendor, slow, area, k=2)
    assert table["vendor"].tolist() == ["a", "b"]
    assert table["spend_area"].tolist() == ["Packaging", "Sales"]
    assert table["slow_share"].tolist() == pytest.approx([2 / 3, 1 / 2])
