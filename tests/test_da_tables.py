"""DA tables (sql/09, sql/10, impact, DFG): definitions B5, B12, B13, D4."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from p2p.analysis.deviations import (
    REWORK_SQL,
    build_da_tables,
    read_da_tables,
    train_thresholds,
)
from p2p.analysis.impact import impact_table
from p2p.analysis.run import mermaid_dfg
from p2p.ml.thresholds import learn_thresholds
from p2p.transform.cases import SPLIT_CUTOFF

FIXTURES = Path(__file__).parent / "fixtures"
BEFORE_GR = "3-way match, invoice before GR"


def _golden_events() -> pd.DataFrame:
    events = pd.read_csv(FIXTURES / "golden_events.csv", dtype=str)
    events["event_seq"] = events["event_seq"].astype(int)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    for column in ("spend_area", "document_type"):
        events[column] = "x"
    events["net_worth_eur"] = 100.0
    return events


@pytest.fixture(scope="module")
def golden() -> dict[str, pd.DataFrame]:
    events = _golden_events()
    with duckdb.connect() as con:
        build_da_tables(con, events, train_thresholds(events))
        return read_da_tables(con)


def test_da_thresholds_equal_the_model_thresholds() -> None:
    """The DA layer may not import p2p.ml: its SQL Kaplan-Meier must give the same P75/P90."""
    events = _golden_events()
    expected, _ = learn_thresholds(events, SPLIT_CUTOFF)
    pd.testing.assert_frame_equal(train_thresholds(events), expected)


def test_deviation_summary_all_row_adds_up(golden: dict[str, pd.DataFrame]) -> None:
    summary = golden["deviation_summary"].set_index("item_category")
    parts = summary.drop(index="All")
    for column in ("n_cases", "n_complete", "n_not_compliant", "n_stale_180"):
        assert summary.loc["All", column] == parts[column].sum()
    shares = summary["compliant_share"].dropna()
    assert ((shares >= 0) & (shares <= 1)).all()


def _rework(events: list[tuple[str, int, str]]) -> dict[str, pd.DataFrame]:
    con = duckdb.connect()
    frame = pd.DataFrame(events, columns=["case_id", "ord", "activity"])
    con.register("ev", frame)
    con.execute("CREATE TABLE core_events AS SELECT * FROM ev")
    con.execute("CREATE TABLE cases AS SELECT DISTINCT case_id, 'cat' AS item_category FROM ev")
    con.execute(
        "CREATE TABLE case_attributes AS SELECT DISTINCT case_id, case_id AS vendor,"
        " 's' AS spend_area, 'd' AS document_type FROM ev"
    )
    con.execute(REWORK_SQL.read_text(encoding="utf-8"))
    return {
        name: con.sql(f"SELECT * FROM {name}").df()
        for name in ("case_rework", "rework_by_dimension", "rework_pareto")
    }


def test_rework_counts_only_the_b13_activities() -> None:
    tables = _rework(
        [
            ("c1", 1, "Create Purchase Order Item"),
            ("c1", 2, "Change Quantity"),
            ("c1", 3, "Record Goods Receipt"),
            ("c1", 4, "Cancel Goods Receipt"),
            ("c1", 5, "Change Approval for Purchase Order"),  # not rework (B13)
            ("c2", 1, "Create Purchase Order Item"),
        ]
    )
    rework = tables["case_rework"].set_index("case_id")
    assert rework.loc["c1", "n_rework"] == 2
    assert rework.loc["c1", "n_change_quantity"] == 1
    assert rework.loc["c1", "n_cancel"] == 1
    assert rework.loc["c2", "n_rework"] == 0  # a case without rework still has a row


def test_rework_pareto_counts_exactly_80_percent() -> None:
    # vendors (= case ids here) with 4 and 1 rework events: the first holds exactly 80%
    events = [("a", 1, "Create Purchase Order Item")]
    events += [("a", k + 2, "Change Price") for k in range(4)]
    events += [("b", 1, "Create Purchase Order Item"), ("b", 2, "Change Price")]
    pareto = _rework(events)["rework_pareto"].set_index("dimension")
    assert pareto.loc["vendor", "values_for_80pct"] == 1
    assert pareto.loc["vendor", "n_rework"] == 5


def test_impact_base_scenario_uses_the_stated_assumptions() -> None:
    base = impact_table(n_invoices=1000, n_rework=60).set_index("scenario").loc["base"]
    assert base["invoice_cost_usd"] == pytest.approx(6000.0)  # APQC $6.00
    assert base["rework_hours"] == pytest.approx(10.0)  # 60 x 10 minutes
    assert base["rework_cost_eur"] == pytest.approx(270.0)  # 600 minutes x EUR 0.45
    assert base["rework_cost_thb"] == pytest.approx(1800.0)  # 600 minutes x THB 3


def test_dfg_draws_only_edges_taken_by_enough_cases() -> None:
    waits = pd.DataFrame(
        {
            "item_category": [BEFORE_GR, BEFORE_GR],
            "from_activity": ["Create", "Create"],
            "to_activity": ["GR", "Change Price"],
            "n_cases": [60, 4],
            "median_wait_days": [10.0, 2.0],
        }
    )
    graph = mermaid_dfg(waits, BEFORE_GR, n_cases=100)
    assert "GR" in graph
    assert "Change_Price" not in graph  # 4% < 5%


def test_value_shares_use_the_first_create_value_clipped_at_zero() -> None:
    """Value shares weight each case by its first Create's value (negative -> 0). The fixture
    used 100 everywhere, so a wrong value join or a later event's value passed unseen."""
    events = _golden_events()
    cases = sorted(events["case_id"].unique())
    first_value = {case: float(10 * (i + 1)) for i, case in enumerate(cases)}
    first_value[cases[0]] = -50.0  # a negative value counts as 0
    order = events.sort_values(["case_id", "timestamp", "event_seq"])
    is_first_create = ~order.loc[
        order["activity"] == "Create Purchase Order Item", "case_id"
    ].duplicated()
    first_create_rows = is_first_create[is_first_create].index
    events["net_worth_eur"] = 9999.0  # every other event: must not be used
    events.loc[first_create_rows, "net_worth_eur"] = events.loc[first_create_rows, "case_id"].map(
        first_value
    )
    with duckdb.connect() as con:
        build_da_tables(con, events, train_thresholds(events))
        summary = read_da_tables(con)["deviation_summary"].set_index("item_category")
        labels = con.sql(
            "SELECT case_slow.case_id, case_slow.slow_p75, case_compliance.compliant "
            "FROM case_slow JOIN case_compliance USING (case_id)"
        ).df()
    labels["value"] = labels["case_id"].map(first_value).clip(lower=0.0)
    labelled = labels.loc[labels["slow_p75"].notna()]
    expected_slow = labelled.loc[labelled["slow_p75"] == 1, "value"].sum() / labelled["value"].sum()
    assert summary.loc["All", "value_eur"] == pytest.approx(labels["value"].sum())
    assert summary.loc["All", "slow_value_share"] == pytest.approx(expected_slow)
    judged = labels.loc[labels["compliant"].notna()]
    expected_bad = (
        judged.loc[~judged["compliant"].astype(bool), "value"].sum() / judged["value"].sum()
    )
    assert summary.loc["All", "not_compliant_value_share"] == pytest.approx(expected_bad)
