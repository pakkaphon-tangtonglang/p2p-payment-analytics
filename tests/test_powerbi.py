"""powerbi.FACT and VENDOR: the dashboard's tables from the case SQL (golden fixture)."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from p2p.analysis.deviations import build_da_tables, train_thresholds
from p2p.analysis.powerbi import FACT, VENDOR

FIXTURES = Path(__file__).parent / "fixtures"


def test_fact_has_one_row_per_case_and_the_case_sql_timings(tmp_path: Path) -> None:
    events = pd.read_csv(FIXTURES / "golden_events.csv", dtype=str)
    events["event_seq"] = events["event_seq"].astype(int)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    events["spend_area"] = "x"
    events["document_type"] = "Standard PO"
    events["net_worth_eur"] = 100.0
    attrs = events.drop_duplicates("case_id")[["case_id", "vendor", "spend_area", "document_type"]]
    attrs = attrs.assign(net_worth_eur=100.0)
    attrs.to_parquet(tmp_path / "attrs.parquet", index=False)
    with duckdb.connect() as con:
        build_da_tables(con, events, train_thresholds(events))
        cases = con.sql("SELECT case_id, first_ci_days, first_ir_days FROM cases").df()
        fact = con.sql(FACT, params=[str(tmp_path / "attrs.parquet")]).df()
    assert len(fact) == len(cases) == events["case_id"].nunique()
    merged = fact.merge(cases, on="case_id", validate="one_to_one")
    # paid = a payment CI (D-B11), the same column the reports use
    assert (merged["paid"] == merged["first_ci_days"].notna()).all()
    both = merged["first_ci_days"].notna() & merged["first_ir_days"].notna()
    later = both & (merged["first_ci_days"] >= merged["first_ir_days"])
    np.testing.assert_allclose(
        merged.loc[later, "days_invoice_to_payment"],
        merged.loc[later, "first_ci_days"] - merged.loc[later, "first_ir_days"],
    )
    assert merged.loc[~later, "days_invoice_to_payment"].isna().all()  # no negative stage


def test_usually_slow_needs_enough_labels_and_a_slow_majority() -> None:
    fact = pd.DataFrame(
        {
            "vendor": ["a"] * 4 + ["b"] * 4 + ["c"] * 2,
            "is_slow": [True, True, True, None, True, False, False, False, True, True],
            "spend_area": ["P", "P", "S", "P", "S", "S", "S", "P", "P", "P"],
        }
    )
    with duckdb.connect() as con:
        con.register("fact", fact)
        out = con.sql(VENDOR, params=[3, 0.5]).df().set_index("vendor").sort_index()
    assert out["n_items"].tolist() == [4, 4, 2]
    assert out["n_labelled"].tolist() == [3, 4, 2]
    assert out["slow_share"].tolist() == [1.0, 0.25, 1.0]
    # c is always slow but has only 2 labelled items (< 3)
    assert out["usually_slow"].tolist() == [True, False, False]
    assert out.loc["a", "main_spend_area"] == "P"


def test_main_spend_area_tie_is_broken_by_name_every_run() -> None:
    # MODE() picked either area on a tie, so three vendors changed area between exports.
    fact = pd.DataFrame(
        {
            "vendor": ["t"] * 4 + ["n"] * 2,
            "is_slow": [None] * 6,
            "spend_area": ["Sales", "Packaging", "Sales", "Packaging", None, None],
        }
    )
    for order in (fact, fact.iloc[::-1].reset_index(drop=True)):
        with duckdb.connect() as con:
            con.register("fact", order)
            out = con.sql(VENDOR, params=[3, 0.5]).df().set_index("vendor")
        assert out.loc["t", "main_spend_area"] == "Packaging"
        assert pd.isna(out.loc["n", "main_spend_area"])
