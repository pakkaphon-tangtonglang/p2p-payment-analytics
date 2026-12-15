"""DA tables from events.parquet: marts for Power BI + reports/da.md.

Run from the project root after the ingest step:  python -m p2p.analysis.run
"""

import logging
import re
from pathlib import Path

import duckdb
import pandas as pd

from p2p.analysis.deviations import build_da_tables, read_da_tables, train_thresholds
from p2p.analysis.impact import impact_table
from p2p.analysis.throughput import (
    MIN_CASES_PER_TRANSITION,
    build_throughput,
    read_throughput_tables,
    slowest_transitions,
)
from p2p.ingest.xes import read_events
from p2p.transform.variants import build_variants, read_variant_tables

EVENTS_PARQUET = Path("data/processed/events.parquet")
MARTS_DIR = Path("data/processed/marts")
REPORT_MD = Path("reports/da.md")
TOP = 10
DFG_MIN_CASE_SHARE = 0.05  # an edge must occur in >= 5% of the category's cases to be drawn
DFG_CATEGORIES = (
    "3-way match, invoice before GR",
    "3-way match, invoice after GR",
    "2-way match",
    "Consignment",
)

log = logging.getLogger(__name__)


def markdown_table(frame: pd.DataFrame) -> str:
    """A GitHub markdown table; floats to 1 decimal, columns named *share* as %."""

    def cell(column: str, value: object) -> str:
        if isinstance(value, float):
            if pd.isna(value):
                return "not reached" if "days" in column else "-"
            if "share" in column:
                return f"{value:.1%}"
            return f"{value:,.1f}"
        if isinstance(value, int):
            return f"{value:,}"
        return str(value)

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = [
        "| " + " | ".join(cell(c, v) for c, v in zip(frame.columns, row, strict=True)) + " |"
        for row in frame.itertuples(index=False)
    ]
    return "\n".join([header, rule, *body])


def mermaid_dfg(waits: pd.DataFrame, category: str, n_cases: int) -> str:
    """Directly-follows graph (visual only): edges in >= DFG_MIN_CASE_SHARE of the cases,
    labelled with the share of cases and the median wait in days."""
    edges = waits.loc[
        (waits["item_category"] == category) & (waits["n_cases"] >= DFG_MIN_CASE_SHARE * n_cases)
    ]

    def node(name: str) -> str:
        return re.sub(r"\W", "_", name)

    lines = ["```mermaid", "flowchart LR"]
    for source, target, cases, wait in zip(
        edges["from_activity"].astype(str).tolist(),
        edges["to_activity"].astype(str).tolist(),
        edges["n_cases"].astype(int).tolist(),
        edges["median_wait_days"].astype(float).tolist(),
        strict=True,
    ):
        label = f"{cases / n_cases:.0%} · {wait:.1f} d"
        lines.append(f'    {node(source)}["{source}"] -->|{label}| {node(target)}["{target}"]')
    lines.append("```")
    return "\n".join(lines)


def variants_section(counts: pd.DataFrame, coverage: pd.DataFrame) -> list[str]:
    top = counts.loc[(counts["definition"] == "exact") & (counts["item_category"] == "All")].head(
        TOP
    )[["variant_rank", "n_cases", "n_complete", "case_share", "cum_share", "variant"]]
    return [
        "## 1. Variants (decision log B12)",
        "",
        "`exact` = every activity in order, repeats kept (main). `collapsed` = a run of the same"
        " activity counted once (secondary). Without 'Vendor creates' (B6): with it the log has"
        " 11,973 exact variants, the number earlier work reports.",
        "",
        markdown_table(coverage),
        "",
        f"Top {TOP} exact variants, whole log:",
        "",
        markdown_table(top),
        "",
    ]


def dfg_section(waits: pd.DataFrame, summary: pd.DataFrame) -> list[str]:
    sizes = summary.set_index("item_category")["n_cases"]
    lines = [
        "## 2. Directly-follows graphs (visual only)",
        "",
        f"Edges taken by >= {DFG_MIN_CASE_SHARE:.0%} of the category's cases; label = share of"
        " cases · median wait in days.",
        "",
    ]
    for category in DFG_CATEGORIES:
        lines += [f"### {category}", "", mermaid_dfg(waits, category, int(sizes[category])), ""]
    return lines


def throughput_section(tables: dict[str, pd.DataFrame]) -> list[str]:
    waits = tables["transition_waits"]
    weekdays = tables["payment_weekdays"].assign(
        payment_month=lambda f: f["payment_month"].dt.strftime("%Y-%m")
    )
    wait_columns = ["from_activity", "to_activity", "n_cases", "median_wait_days", "p90_wait_days"]
    return [
        "## 3. Throughput (decision log B7)",
        "",
        "Main number: days from Create to the first payment (B1); consignment: Create to the"
        " first goods receipt (B2). Open items are censored at the log end; a real delete (B3)"
        " is a competing event (the item can never be paid), so `median_days` and `p90_days`"
        " come from the Aalen-Johansen cumulative incidence: the first day the paid share"
        " reaches 50% / 90% (empty = never reached; `highest_incidence` = the share reached at"
        " the end). `km_*` treats deletes as censored (1 - Kaplan-Meier), which overstates the"
        " paid share and so gives shorter days. `done_only_*` uses finished items only, as most"
        " earlier work did: it is shorter because the slow items are still open.",
        "",
        markdown_table(tables["throughput_summary"]),
        "",
        f"Longest waits between consecutive steps, all categories (>= {MIN_CASES_PER_TRANSITION}"
        " cases per step pair), by median:",
        "",
        markdown_table(slowest_transitions(waits, "All", "median_wait_days", TOP)[wait_columns]),
        "",
        "By total wait (where most of the waiting adds up):",
        "",
        markdown_table(
            slowest_transitions(waits, "All", "total_wait_days", TOP)[
                [*wait_columns, "total_wait_days"]
            ]
        ),
        "",
        "Payment CIs per month by weekday (Europe/Amsterdam, decision log D2):",
        "",
        markdown_table(weekdays),
        "",
    ]


def deviation_section(summary: pd.DataFrame, thresholds: pd.DataFrame) -> list[str]:
    return [
        "## 4. Deviations (decision log B5, B4, B10, D3)",
        "",
        "Compliance is judged on complete items only (`complete_share` shows how many that is);"
        " `compliant_ckm_share` = the order-matched check of earlier work (B8), for comparison."
        " Slow = still unpaid at the category P75 learned on the train view (thresholds below)."
        " Values are the data owner's scaled amounts: read them as shares only.",
        "",
        markdown_table(summary),
        "",
        "Thresholds (Kaplan-Meier on the view as of T):",
        "",
        markdown_table(thresholds),
        "",
    ]


def rework_section(by_dimension: pd.DataFrame, pareto: pd.DataFrame) -> list[str]:
    columns = [
        "dim_value",
        "n_cases",
        "n_rework",
        "n_change_price",
        "n_change_quantity",
        "n_cancel",
        "reworked_share",
        "rework_per_100_cases",
        "rework_share",
    ]
    lines = [
        "## 5. Rework (decision log B13)",
        "",
        "Rework event = Change Price, Change Quantity, Cancel Goods Receipt, Cancel Invoice"
        " Receipt, Cancel Subsequent Invoice. Pareto: fewest values holding >= 80% of the events.",
        "",
        markdown_table(pareto),
        "",
    ]
    for dimension in ("item_category", "document_type", "spend_area", "vendor"):
        rows = by_dimension.loc[by_dimension["dimension"] == dimension].head(TOP)
        lines += [f"Top {TOP} by rework events: {dimension}", "", markdown_table(rows[columns]), ""]
    return lines


def impact_section(
    impact: pd.DataFrame, slow_value: float, not_compliant_value: float
) -> list[str]:
    return [
        "## 6. Impact (assumptions, not measurements)",
        "",
        "Invoices = 'Record Invoice Receipt' events as recorded (cancelled ones were processed"
        " too) x APQC cost per invoice (Western, external; US dollars). Rework = rework events x"
        " assumed minutes x labour rate (decision log D4). low/base/high move every assumption the"
        " same way: a range, not a confidence interval.",
        "",
        markdown_table(impact),
        "",
        f"Share of (scaled) value in items that were slow: {slow_value:.1%};"
        f" in complete items that were not compliant: {not_compliant_value:.1%}.",
        "",
    ]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    events = read_events(EVENTS_PARQUET)
    thresholds = train_thresholds(events)
    with duckdb.connect() as con:
        build_da_tables(con, events, thresholds)
        build_variants(con)
        build_throughput(con)
        tables = {**read_da_tables(con), **read_throughput_tables(con)}
        variant_counts, variant_coverage = read_variant_tables(con)
        n_invoices = con.execute(
            "SELECT COUNT(*) FROM core_events WHERE activity = 'Record Invoice Receipt'"
        ).fetchone()
    if n_invoices is None:
        msg = "no invoice count"
        raise ValueError(msg)
    impact = impact_table(int(n_invoices[0]), int(tables["case_rework"]["n_rework"].sum()))
    tables["impact"] = impact

    MARTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(MARTS_DIR / f"{name}.parquet", index=False)

    deviations = tables["deviation_summary"]
    whole_log = deviations.loc[deviations["item_category"] == "All"]
    lines = [
        "# DA findings",
        "",
        "Full log (Create 2018 to 2019-01-18). Built by `python -m p2p.analysis.run`;"
        " the same tables are the marts Power BI reads.",
        "",
        *variants_section(variant_counts, variant_coverage),
        *dfg_section(tables["transition_waits"], tables["throughput_summary"]),
        *throughput_section(tables),
        *deviation_section(deviations, thresholds),
        *rework_section(tables["rework_by_dimension"], tables["rework_pareto"]),
        *impact_section(
            impact,
            float(whole_log["slow_value_share"].iloc[0]),
            float(whole_log["not_compliant_value_share"].iloc[0]),
        ),
    ]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s and %d marts", REPORT_MD, len(tables))


if __name__ == "__main__":
    main()
