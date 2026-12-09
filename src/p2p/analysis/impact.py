"""Impact in minutes and money: counts x external benchmarks and stated assumptions (PLAN DA 5).

Every number here is an assumption or a Western benchmark, not something the log measures:
- invoice processing cost: APQC median $6.00 per invoice (range $2.07 to $10.00), US dollars
- rework minutes per event: 5 / 10 / 20 (no published benchmark exists)
- labour: EUR 0.45 per minute (range 0.30 to 0.75) and THB 3 per minute (range 2 to 4) (D4)
"""

import pandas as pd

APQC_USD_PER_INVOICE = {"low": 2.07, "base": 6.00, "high": 10.00}
REWORK_MINUTES = {"low": 5.0, "base": 10.0, "high": 20.0}
EUR_PER_MINUTE = {"low": 0.30, "base": 0.45, "high": 0.75}
THB_PER_MINUTE = {"low": 2.0, "base": 3.0, "high": 4.0}
SCENARIOS = ("low", "base", "high")


def impact_table(n_invoices: int, n_rework: int) -> pd.DataFrame:
    """One row per scenario; low/high move every assumption the same way (a range, not a CI)."""
    rows: list[dict[str, object]] = []
    for scenario in SCENARIOS:
        minutes = n_rework * REWORK_MINUTES[scenario]
        rows.append(
            {
                "scenario": scenario,
                "n_invoices": n_invoices,
                "invoice_cost_usd": n_invoices * APQC_USD_PER_INVOICE[scenario],
                "n_rework_events": n_rework,
                "rework_hours": minutes / 60.0,
                "rework_cost_eur": minutes * EUR_PER_MINUTE[scenario],
                "rework_cost_thb": minutes * THB_PER_MINUTE[scenario],
            }
        )
    return pd.DataFrame(rows)
