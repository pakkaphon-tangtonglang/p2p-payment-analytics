"""Alarm cost model (decision log D4-D7) and rule first hits: hand-computed costs, thresholds that
do not depend on the wage, and rules that count only before the P75 day."""

import numpy as np
import pandas as pd
import pytest

from p2p.ml import alarms as al
from p2p.rules.first_hits import first_rule_hits, snapshot_days

BEFORE_GR = "3-way match, invoice before GR"


def _set(p: list[float], slow: list[bool], rule: list[bool]) -> al.AlarmSet:
    n = len(p)
    return al.AlarmSet(
        fold=3,
        landmark="L0",
        case_id=pd.Series([f"{i}_1" for i in range(n)]),
        p_slow={"cox": np.array(p, dtype=float)},
        slow=np.array(slow, dtype=bool),
        rule_hit=np.array(rule, dtype=bool),
        landmark_ts=pd.Series(pd.date_range("2018-08-01", periods=n, freq="D", tz="UTC")),
        vendor=pd.Series([f"v{i % 2}" for i in range(n)]),
        value_eur=np.full(n, 100.0),
    )


def test_policy_cost_by_hand() -> None:
    params = al.CostParams(alarm=10.0, slow=30.0, effectiveness=0.5, compensation=4.0)
    slow = np.array([True, False, True])
    # chased slow: 10 + 0.5 * 30 = 25 · chased not slow: 10 + 4 = 14 · unchased slow: 30
    assert al.policy_cost(slow, np.array([True, True, False]), params) == 25 + 14 + 30
    assert al.policy_cost(slow, np.zeros(3, dtype=bool), params) == 60


def test_analytic_threshold() -> None:
    assert al.analytic_threshold(al.CostParams()) == pytest.approx(10 / 15)  # D7: 0.67
    with_comp = al.CostParams(compensation=5.0)
    assert al.analytic_threshold(with_comp) == pytest.approx(15 / 20)


def test_tuned_threshold_ignores_the_wage() -> None:
    # D4: costs in minutes on both sides, so any per-minute rate (scaling) gives the same threshold
    rng = np.random.default_rng(8)
    p = rng.random(500)
    slow = rng.random(500) < p
    rule = rng.random(500) < 0.05
    base = al.CostParams()
    scaled = al.CostParams(alarm=base.alarm * 7.3, slow=base.slow * 7.3)
    assert al.tune_threshold(p, slow, rule, base) == al.tune_threshold(p, slow, rule, scaled)


def test_tuned_threshold_is_the_cheapest() -> None:
    rng = np.random.default_rng(9)
    p = rng.random(300)
    slow = rng.random(300) < p
    rule = np.zeros(300, dtype=bool)
    params = al.CostParams()
    theta = al.tune_threshold(p, slow, rule, params)
    best = al.policy_cost(slow, p > theta, params)
    assert all(best <= al.policy_cost(slow, p > t, params) for t in al.THRESHOLD_GRID)


def test_breakeven_of_a_perfect_model() -> None:
    # alarms only on slow items: each saves e * S - a = 0.5 * 10 r - 10 > 0 from r > 2
    alarm_set = _set([1.0, 0.0, 1.0, 0.0], [True, False, True, False], [False] * 4)
    assert al.breakeven_ratio(alarm_set, "cox") == 2.25


def test_model_adds_nothing_when_rules_catch_every_slow_item() -> None:
    alarm_set = _set([0.9, 0.1, 0.8], [True, False, True], [True, False, True])
    assert al.saving_over_rules(alarm_set, "cox", al.CostParams(), 0.5) == 0.0


def test_policy_rows_count_interventions_once() -> None:
    alarm_set = _set([0.9, 0.9, 0.1], [True, False, True], [True, False, True])
    rows = {r["policy"]: r for r in al.policy_rows(alarm_set, "cox", 0.5, al.CostParams())}
    assert rows["model + rules"]["n_interventions"] == 3
    assert rows["none"]["minutes"] == 60.0
    assert rows["rules only"]["precision"] == 1.0
    assert rows["model only"]["recall"] == 0.5


def test_sign_holds_reports_a_flip() -> None:
    rows = [
        {
            "landmark": "L0",
            "alarm_minutes": 10.0,
            "compensation": 0.0,
            "ratio": r,
            "effectiveness": e,
            "saving_vs_rules": 1.0 if r >= 4 else -1.0,
        }
        for r in al.CHECK_RATIOS
        for e in al.EFFECTIVENESS
    ]
    verdict = al.sign_holds(pd.DataFrame(rows))["L0"]
    assert verdict.startswith("sign flips")
    assert "4x/0.25" in verdict
    always = pd.DataFrame(rows).assign(saving_vs_rules=1.0)
    assert al.sign_holds(always)["L0"].startswith("model + rules beats")


def test_rule_hit_must_come_before_the_p75_day() -> None:
    deadline = pd.Timestamp("2018-09-01T00:00:00Z")
    rows = pd.DataFrame({"case_id": ["a", "b", "c", "d"], "deadline_ts": deadline})
    hits = pd.DataFrame(
        {
            "case_id": ["a", "b", "c", "d"],
            "rule": ["rule_a", "rule_b", "rule_a", "rule_d"],
            "first_hit_ts": [
                deadline - pd.Timedelta(days=1),
                deadline,
                deadline + pd.Timedelta(days=1),
                deadline - pd.Timedelta(days=5),
            ],
        }
    )
    # a: before · b: on the P75 day (too late) · c: after · d: rule d never prevents
    assert al.rule_hits_before(hits, rows).tolist() == [True, False, False, False]


# --- first hits from daily snapshots -------------------------------------------------------


def _events(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["case_id", "activity", "timestamp"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["event_seq"] = np.arange(len(frame))
    frame["purchasing_document"] = frame["case_id"].str.split("_").str[0]
    frame["item_category"] = BEFORE_GR
    frame["vendor"] = "v1"
    frame["item_type"] = "Standard"
    return frame


THRESHOLDS = pd.DataFrame({"item_category": [BEFORE_GR], "p75_days": [100.0], "p90_days": [130.0]})


def test_first_hit_is_the_first_midnight_past_seven_days() -> None:
    events = _events(
        [
            ("1_1", "Create Purchase Order Item", "2018-06-01T08:00:00Z"),
            ("1_1", "Record Invoice Receipt", "2018-06-02T10:00:00Z"),  # no GR: rule a
            ("9_1", "Create Purchase Order Item", "2018-05-01T08:00:00Z"),  # before created_from
            ("9_1", "Record Invoice Receipt", "2018-06-02T10:00:00Z"),
        ]
    )
    days = snapshot_days(pd.Timestamp("2018-06-01T00:00:00Z"), pd.Timestamp("2018-06-12T00:00:00Z"))
    hits = first_rule_hits(events, pd.Timestamp("2018-05-19T00:00:00Z"), THRESHOLDS, days)
    assert hits["case_id"].tolist() == ["1_1"]
    assert hits["rule"].tolist() == ["rule_a"]
    # IR 06-02 10:00 + 7 days = 06-09 10:00 -> first snapshot after that is 06-10 00:00
    assert hits["first_hit_ts"].iloc[0] == pd.Timestamp("2018-06-10T00:00:00Z")


def test_a_later_receipt_does_not_move_the_first_hit() -> None:
    events = _events(
        [
            ("1_1", "Create Purchase Order Item", "2018-06-01T08:00:00Z"),
            ("1_1", "Record Invoice Receipt", "2018-06-02T10:00:00Z"),
            ("1_1", "Record Goods Receipt", "2018-06-11T10:00:00Z"),  # rule a stops, b may start
        ]
    )
    days = snapshot_days(pd.Timestamp("2018-06-01T00:00:00Z"), pd.Timestamp("2018-06-25T00:00:00Z"))
    hits = first_rule_hits(events, pd.Timestamp("2018-05-19T00:00:00Z"), THRESHOLDS, days)
    first = dict(zip(hits["rule"], hits["first_hit_ts"], strict=True))
    assert first["rule_a"] == pd.Timestamp("2018-06-10T00:00:00Z")
    # IR before GR, no Remove Payment Block: GR 06-11 10:00 + 7 days -> 06-19 00:00
    assert first["rule_b"] == pd.Timestamp("2018-06-19T00:00:00Z")


def test_rules_that_already_catch_every_slow_item_leave_no_alarm() -> None:
    # without the rules the best threshold would alarm the slow items (p = 0.6)
    p = np.array([0.6, 0.6, 0.5, 0.5])
    slow = np.array([True, True, False, False])
    params = al.CostParams()
    assert al.tune_threshold(p, slow, np.zeros(4, dtype=bool), params) < 0.6
    assert al.tune_threshold(p, slow, slow.copy(), params) == 1.0


def test_snapshots_are_the_midnights_after_start() -> None:
    days = snapshot_days(pd.Timestamp("2018-06-01T10:00:00Z"), pd.Timestamp("2018-06-03T05:00:00Z"))
    assert days == list(pd.date_range("2018-06-02", "2018-06-04", freq="D", tz="UTC"))
