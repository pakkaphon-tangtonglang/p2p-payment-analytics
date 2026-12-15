"""Star schema for the Power BI dashboard, from the DuckDB tables the transform step built.

fact_po_item: one row per purchase-order item (all categories), with its days from Create to
    goods receipt, invoice and first payment, the slow label (B4: unpaid on the category's P75
    day, NULL when not labelled), 3-way compliance and value.
dim_vendor: one row per vendor: items, slow share among labelled items, and "usually slow"
    (slow share >= 0.5 over at least MIN_VENDOR_ITEMS labelled items; E5's idea, described
    over the whole log here: a dashboard describes, it does not predict).
dim_category: the item categories with their P75 / P90 days.
payment_weekday: per month, the share of payments cleared on a Thursday / Friday.
payment_runs_weekly: the weekly run list's results on the test weeks (reports/).
Dates go in as dates; the dashboard builds its own calendar table.
The case tables are rebuilt in memory exactly as p2p.analysis.run builds them (same
thresholds learned on the view as of T), so every number matches reports/da.md.
Run from the project root after p2p.analysis.run (it reads its case_attributes mart):
    python -m p2p.analysis.powerbi
Writes data/processed/marts/powerbi/*.parquet.
"""

import logging
from pathlib import Path

import duckdb

from p2p.analysis.deviations import build_da_tables, train_thresholds
from p2p.ingest.xes import read_events

EVENTS = Path("data/processed/events.parquet")
MARTS = Path("data/processed/marts")
OUT = MARTS / "powerbi"
RUNS_WEEKLY = Path("reports/payment_runs_weekly.parquet")
MIN_VENDOR_ITEMS = 30
USUALLY_SLOW = 0.5

log = logging.getLogger(__name__)

FACT = """
SELECT
    cases.case_id,
    cases.purchasing_document,
    attrs.vendor,
    COALESCE(attrs.spend_area, '(missing)') AS spend_area,
    attrs.document_type,
    cases.item_category,
    CAST(timezone('Europe/Amsterdam', cases.create_ts) AS DATE) AS create_date,
    cases.first_ci_days IS NOT NULL AS paid,
    cases.first_ci_days AS days_to_first_payment,
    cases.first_gr_days AS days_to_goods_receipt,
    cases.first_ir_days AS days_to_invoice,
    CASE WHEN cases.first_ci_days >= cases.first_ir_days
        THEN cases.first_ci_days - cases.first_ir_days END AS days_invoice_to_payment,
    case_slow.slow_p75 AS is_slow,
    compliance.compliant AS is_compliant,
    cases.is_complete,
    cases.deleted_for_real AS is_deleted,
    attrs.net_worth_eur AS value_eur
FROM cases
INNER JOIN read_parquet(?) AS attrs ON cases.case_id = attrs.case_id
LEFT JOIN case_slow ON cases.case_id = case_slow.case_id
LEFT JOIN case_compliance AS compliance ON cases.case_id = compliance.case_id
"""

VENDOR = """
WITH main_area AS (
    -- most frequent spend area; a tie goes to the first name, so every export gives the same
    SELECT vendor, spend_area AS main_spend_area
    FROM fact
    WHERE spend_area IS NOT NULL
    GROUP BY vendor, spend_area
    QUALIFY ROW_NUMBER() OVER (PARTITION BY vendor ORDER BY COUNT(*) DESC, spend_area) = 1
)
SELECT
    fact.vendor,
    COUNT(*) AS n_items,
    COUNT(is_slow) AS n_labelled,
    AVG(CAST(is_slow AS DOUBLE)) AS slow_share,
    COUNT(is_slow) >= ? AND AVG(CAST(is_slow AS DOUBLE)) >= ? AS usually_slow,
    ANY_VALUE(main_area.main_spend_area) AS main_spend_area
FROM fact
LEFT JOIN main_area ON fact.vendor = main_area.vendor
GROUP BY fact.vendor
"""

CATEGORY = """
SELECT
    fact.item_category,
    COUNT(*) AS n_items,
    ANY_VALUE(thresholds.p75_days) AS p75_days,
    ANY_VALUE(thresholds.p90_days) AS p90_days
FROM fact
LEFT JOIN thresholds ON fact.item_category = thresholds.item_category
GROUP BY fact.item_category
"""


def build(con: duckdb.DuckDBPyConnection) -> dict[str, duckdb.DuckDBPyRelation]:
    fact = con.sql(FACT, params=[str(MARTS / "case_attributes.parquet")])
    con.register("fact", fact.df())
    return {
        "fact_po_item": con.sql("SELECT * FROM fact"),
        "dim_vendor": con.sql(VENDOR, params=[MIN_VENDOR_ITEMS, USUALLY_SLOW]),
        "dim_category": con.sql(CATEGORY),
        "payment_weekday": con.sql(
            "SELECT * FROM read_parquet(?)", params=[str(MARTS / "payment_weekdays.parquet")]
        ),
        "payment_runs_weekly": con.sql(
            "SELECT CAST(snapshot AS DATE) AS week_wednesday, * EXCLUDE (snapshot)"
            " FROM read_parquet(?)",
            params=[str(RUNS_WEEKLY)],
        ),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    events = read_events(EVENTS)
    with duckdb.connect() as con:
        build_da_tables(con, events, train_thresholds(events))
        for name, relation in build(con).items():
            path = OUT / f"{name}.parquet"
            relation.write_parquet(str(path))
            log.info("%s: %d rows -> %s", name, len(relation), path)


if __name__ == "__main__":
    main()
