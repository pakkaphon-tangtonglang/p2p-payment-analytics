"""Weekly payment-run snapshots (p2p.ml.payment_runs): only the past enters a snapshot."""

import numpy as np
import pandas as pd
import pytest

from p2p.ml import payment_runs as pr

SNAP = pd.Timestamp("2018-06-06T00:00:00Z")  # a Wednesday
CAT = "3-way match, invoice before GR"


def _events(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """(case_id, activity, timestamp, vendor) -> an events frame with the columns used."""
    frame = pd.DataFrame(rows, columns=["case_id", "activity", "timestamp", "vendor"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
    frame["event_seq"] = np.arange(len(frame))
    frame["spend_area"] = "Packaging"
    frame["document_type"] = "Standard PO"
    frame["company"] = "c1"
    frame["net_worth_eur"] = 100.0
    return frame


def _paid(rows: list[tuple[str, str, str | None]]) -> pd.DataFrame:
    """(case_id, create, paid or None) -> paid_times output."""
    create = pd.to_datetime([r[1] for r in rows], utc=True, format="ISO8601")
    paid = pd.to_datetime([r[2] for r in rows], utc=True, format="ISO8601")
    return pd.DataFrame(
        {
            "case_id": [r[0] for r in rows],
            "purchasing_document": [r[0] for r in rows],
            "item_category": CAT,
            "create_ts": create,
            "paid_ts": paid,
        }
    )


EVENTS = _events(
    [
        ("open", pr.CREATE, "2018-05-01", "v1"),
        ("open", pr.GR, "2018-05-20", "v1"),
        ("open", pr.IR, "2018-06-06 00:00", "v1"),  # at the snapshot: not known yet
        ("paid_before", pr.CREATE, "2018-05-01", "v1"),
        ("deleted", pr.CREATE, "2018-05-01", "v1"),
        ("deleted", pr.DELETE, "2018-06-01", "v1"),
        # deleted by mistake and reactivated before the snapshot: open again (D-B3)
        ("undeleted", pr.CREATE, "2018-05-01", "v1"),
        ("undeleted", pr.DELETE, "2018-05-03", "v1"),
        ("undeleted", pr.REACTIVATE, "2018-05-04", "v1"),
        ("in_run", pr.CREATE, "2018-05-02", "v1"),
        ("in_run", pr.IR, "2018-05-10", "v1"),
        ("future", pr.CREATE, "2018-06-07", "v1"),
    ]
)
PAID = _paid(
    [
        ("open", "2018-05-01", None),
        ("paid_before", "2018-05-01", "2018-05-31"),
        ("deleted", "2018-05-01", None),
        ("undeleted", "2018-05-01", None),
        ("in_run", "2018-05-02", "2018-06-07 12:00"),
        ("future", "2018-06-07", None),
    ]
)

MARKS = pr.delete_marks(EVENTS)


def test_snapshot_keeps_open_items_and_cuts_their_history() -> None:
    items = pr.first_times(EVENTS)
    rows = pr.snapshot_rows(SNAP, PAID, items, pr.terms_history(items, PAID), 1.0, MARKS)
    by_case = rows.set_index("case_id")
    # paid / deleted before, not yet created are out; a delete undone by a reactivate is not
    assert sorted(by_case.index) == ["in_run", "open", "undeleted"]
    assert by_case.loc["open", "has_gr"] == 1.0
    assert by_case.loc["open", "has_ir"] == 0.0  # IR at 00:00 of the snapshot is not before it
    assert np.isnan(by_case.loc["open", "days_since_ir"])
    assert by_case.loc["in_run", "days_since_ir"] == pytest.approx(27.0)
    assert by_case.loc["in_run", "paid_this_run"]
    assert not by_case.loc["open", "paid_this_run"]


def test_label_window_is_seven_days() -> None:
    items = pr.first_times(EVENTS)
    paid = PAID.copy()
    paid.loc[paid["case_id"] == "in_run", "paid_ts"] = SNAP + pd.Timedelta(days=7)
    rows = pr.snapshot_rows(SNAP, paid, items, pr.terms_history(items, paid), 1.0, MARKS)
    assert not rows.set_index("case_id").loc["in_run", "paid_this_run"]  # next week's run


def test_vendor_terms_use_only_payments_before_the_snapshot() -> None:
    history = pd.DataFrame(
        {
            "vendor": ["v1", "v1"],
            "paid_ts": pd.to_datetime(["2018-06-01", "2018-06-06"], utc=True),
            "log_lag": [3.0, 100.0],  # the second is paid exactly at the snapshot
        }
    )
    queries = pd.DataFrame({"vendor": ["v1", "v2"], "at_ts": [SNAP, SNAP]})
    terms, seen = pr.vendor_terms_before(queries, history, prior=1.0)
    smoothing = pr.TERMS_SMOOTHING
    assert terms[0] == pytest.approx((3.0 + smoothing * 1.0) / (1.0 + smoothing))
    assert seen.tolist() == [1.0, 0.0]
    assert terms[1] == pytest.approx(1.0)  # unseen vendor -> prior


def test_terms_history_measures_ir_to_payment() -> None:
    items = pr.first_times(EVENTS)
    history = pr.terms_history(items, PAID)
    assert history["log_lag"].tolist() == pytest.approx([np.log1p(28.5)])  # in_run only


def test_state_baseline_falls_back_to_the_overall_rate() -> None:
    train = pd.DataFrame(
        {
            "item_category": [CAT] * 4,
            "has_gr": [1.0, 1.0, 0.0, 0.0],
            "has_ir": [1.0, 1.0, 0.0, 0.0],
            "days_since_ir": [3.0, 4.0, np.nan, np.nan],
            "paid_this_run": [True, False, False, False],
        }
    )
    baseline = pr.fit_state_baseline(train)
    unseen = train.iloc[[0]].assign(item_category="2-way match")
    assert baseline.predict(train.iloc[[0, 2]]).tolist() == pytest.approx([0.5, 0.0])
    assert baseline.predict(unseen).tolist() == pytest.approx([0.25])


def test_wednesdays_are_wednesdays() -> None:
    days = pr.wednesdays(pd.Timestamp("2018-06-01", tz="UTC"), pd.Timestamp("2018-06-30", tz="UTC"))
    assert [d.day for d in days] == [6, 13, 20, 27]
    assert {d.dayofweek for d in days} == {2}


def test_run_calendar_counts_only_past_weeks() -> None:
    paid = _paid(
        [
            ("a", "2018-05-01", "2018-06-05"),  # last week
            ("b", "2018-05-01", "2018-06-05"),
            ("c", "2018-05-01", "2018-05-24"),  # two weeks before
            ("d", "2018-05-01", "2018-06-06 00:00"),  # at the snapshot: not in the past
            ("e", "2018-05-01", None),
        ]
    )
    shares = pr.recent_run_sizes(SNAP, paid)
    assert shares["paid_share_week_minus_1"] == pytest.approx(2 / 3)
    assert shares["paid_share_week_minus_2"] == pytest.approx(1 / 3)
    assert shares["paid_share_week_minus_3"] == 0.0
