"""Throughput (sql/08): Kaplan-Meier in SQL, waits between steps, payment weekdays."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from p2p.analysis.throughput import build_throughput, read_throughput_tables
from p2p.ml.survival_adapters import km_quantiles

PAY = "3-way match, invoice before GR"
CONSIGNMENT = "Consignment"


def _cases(rows: list[dict[str, object]]) -> pd.DataFrame:
    base: dict[str, object] = {
        "in_payment_model": True,
        "duration_days": None,
        "event_observed": None,
        "consignment_duration_days": None,
        "consignment_event_observed": None,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def _build(cases: pd.DataFrame, events: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    if events is None:
        events = pd.DataFrame(
            {
                "case_id": pd.Series(dtype=str),
                "activity": pd.Series(dtype=str),
                "ord": pd.Series(dtype="int64"),
                "event_ts": pd.Series(dtype="datetime64[ns, UTC]"),
                "is_payment": pd.Series(dtype=bool),
            }
        )
    with duckdb.connect() as con:
        con.register("cases_input", cases)
        con.register("events_input", events)
        con.execute(
            """
            CREATE TABLE cases AS SELECT
                case_id::VARCHAR AS case_id, item_category::VARCHAR AS item_category,
                in_payment_model::BOOLEAN AS in_payment_model,
                duration_days::DOUBLE AS duration_days,
                event_observed::INTEGER AS event_observed,
                consignment_duration_days::DOUBLE AS consignment_duration_days,
                consignment_event_observed::INTEGER AS consignment_event_observed
            FROM cases_input
            """
        )
        con.execute("CREATE TABLE core_events AS SELECT * FROM events_input")
        build_throughput(con)
        return read_throughput_tables(con)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_sql_kaplan_meier_matches_lifelines(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 400
    t = np.round(rng.exponential(60, n))  # whole days: many ties
    done = rng.random(n) < 0.7
    cases = _cases(
        [
            {
                "case_id": f"c{k}",
                "item_category": PAY,
                "duration_days": t[k],
                "event_observed": int(done[k]),
            }
            for k in range(n)
        ]
    )
    summary = _build(cases)["throughput_summary"].set_index("item_category")
    median, p90 = km_quantiles(t.astype(float), done, [0.5, 0.9])
    expected = [np.nan if q.days is None else q.days for q in (median, p90)]
    actual = summary.loc[PAY, ["km_median_days", "km_p90_days"]].to_numpy(dtype=float)
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert summary.loc[PAY, "km_lowest_survival"] == pytest.approx(median.lowest_survival)


def test_median_counts_censored_items_and_exact_half() -> None:
    # 4 items: done at 10 and 20, censored at 15 and 30. S(10) = 3/4, S(20) = 3/4 * 1/2 = 3/8
    # -> median 20; S never reaches 0.1 -> P90 not reached. Finished-only median = 15.
    rows = [(10, 1), (15, 0), (20, 1), (30, 0)]
    cases = _cases(
        [
            {"case_id": f"c{k}", "item_category": PAY, "duration_days": t, "event_observed": e}
            for k, (t, e) in enumerate(rows)
        ]
    )
    row = _build(cases)["throughput_summary"].iloc[0]
    assert row["km_median_days"] == 20
    assert pd.isna(row["km_p90_days"])
    assert row["done_only_median_days"] == 15
    assert row["share_not_done"] == pytest.approx(0.5)
    # exactly one half: done at 5 and 6 of 4 items with 2 censored later -> S(6) = 0.5
    half = _cases(
        [
            {"case_id": f"h{k}", "item_category": PAY, "duration_days": t, "event_observed": e}
            for k, (t, e) in enumerate([(5, 1), (6, 1), (9, 0), (9, 0)])
        ]
    )
    assert _build(half)["throughput_summary"].iloc[0]["km_median_days"] == 6


def test_consignment_uses_first_goods_receipt() -> None:
    cases = _cases(
        [
            {"case_id": "p1", "item_category": PAY, "duration_days": 40, "event_observed": 1},
            {
                "case_id": "k1",
                "item_category": CONSIGNMENT,
                "in_payment_model": False,
                "consignment_duration_days": 3,
                "consignment_event_observed": 1,
            },
        ]
    )
    summary = _build(cases)["throughput_summary"].set_index("item_category")
    assert summary.loc[CONSIGNMENT, "measure"] == "Create -> first GR"
    assert summary.loc[CONSIGNMENT, "km_median_days"] == 3
    assert summary.loc[PAY, "measure"] == "Create -> first payment"


def test_waits_between_consecutive_steps_and_thursday_in_amsterdam() -> None:
    cases = _cases(
        [{"case_id": "c1", "item_category": PAY, "duration_days": 9, "event_observed": 1}]
    )
    ts = pd.to_datetime(
        [
            "2018-03-01T08:00:00Z",  # Create
            "2018-03-03T08:00:00Z",  # GR, 2 days later
            "2018-03-03T20:00:00Z",  # IR, 0.5 days later
            "2018-03-08T23:30:00Z",  # CI: Thursday 23:30 UTC = Friday 00:30 in Amsterdam
        ],
        utc=True,
    )
    events = pd.DataFrame(
        {
            "case_id": "c1",
            "activity": ["Create", "GR", "IR", "Clear Invoice"],
            "ord": [1, 2, 3, 4],
            "event_ts": ts,
            "is_payment": [False, False, False, True],
        }
    )
    tables = _build(cases, events)
    waits = tables["transition_waits"]
    mine = waits.loc[waits["item_category"] == PAY].set_index(["from_activity", "to_activity"])
    assert mine.loc[("Create", "GR"), "median_wait_days"] == pytest.approx(2.0)
    assert mine.loc[("GR", "IR"), "median_wait_days"] == pytest.approx(0.5)
    assert len(mine) == 3  # the last event has no next step
    assert len(waits.loc[waits["item_category"] == "All"]) == 3
    weekdays = tables["payment_weekdays"].iloc[0]
    assert weekdays["thursday_share"] == 0.0
    assert weekdays["friday_share"] == 1.0
