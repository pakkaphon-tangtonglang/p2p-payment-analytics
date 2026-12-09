"""P75/P90 per item category: Kaplan-Meier on the training view, then the D-B4 rules.

Glossary "P75" / "P90": KM time by which 75% / 90% of the category is paid, deleted POs
censored, learned only from what was known before the cutoff T and then locked.
"""

import duckdb
import numpy as np
import pandas as pd

from p2p.ml.survival_adapters import km_quantiles
from p2p.transform.cases import THRESHOLD_COLUMNS, build_cases_as_of

SLOW_SHARE = 0.75
URGENT_SHARE = 0.90
# D-B4 rev. 1.3: P90 not reached -> urgent at 180 days (AP aging bucket, not a statistic),
# only for a category that has a P75
URGENT_FALLBACK_DAYS = 180.0

KM_COLUMNS = [
    "item_category",
    "n_cases",
    "n_paid",
    "km_p75_days",
    "km_p90_days",
    "km_lowest_survival",
]


def training_outcomes(events: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """item_category, duration_days, event_observed for payment-model items as of `cutoff`."""
    with duckdb.connect() as con:
        build_cases_as_of(con, events, cutoff)
        return con.sql(
            """
            SELECT item_category, duration_days, event_observed
            FROM cases
            WHERE in_payment_model
            ORDER BY case_id
            """
        ).df()


def km_per_category(outcomes: pd.DataFrame) -> pd.DataFrame:
    """One row per category: KM P75 / P90 in days (NaN = not reached) and where KM stops."""
    rows: list[dict[str, object]] = []
    for category, group in outcomes.groupby("item_category", sort=True):
        slow, urgent = km_quantiles(
            group["duration_days"].to_numpy(dtype=np.float64),
            group["event_observed"].to_numpy(dtype=np.int64) == 1,
            [SLOW_SHARE, URGENT_SHARE],
        )
        rows.append(
            {
                "item_category": str(category),
                "n_cases": len(group),
                "n_paid": int((group["event_observed"] == 1).sum()),
                "km_p75_days": np.nan if slow.days is None else slow.days,
                "km_p90_days": np.nan if urgent.days is None else urgent.days,
                "km_lowest_survival": slow.lowest_survival,
            }
        )
    return pd.DataFrame(rows, columns=KM_COLUMNS)


def choose_thresholds(km: pd.DataFrame) -> pd.DataFrame:
    """D-B4 rev. 1.3: no P75 -> category left out (no labels); no P90 -> 180 days."""
    has_p75 = km.loc[km["km_p75_days"].notna()]
    chosen = pd.DataFrame(
        {
            "item_category": has_p75["item_category"],
            "p75_days": has_p75["km_p75_days"],
            "p90_days": has_p75["km_p90_days"].fillna(URGENT_FALLBACK_DAYS),
        }
    )
    return chosen[THRESHOLD_COLUMNS].reset_index(drop=True)


def learn_thresholds(
    events: pd.DataFrame, cutoff: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(thresholds for build_slow_labels, KM table for the report) from data before `cutoff`."""
    km = km_per_category(training_outcomes(events, cutoff))
    return choose_thresholds(km), km
