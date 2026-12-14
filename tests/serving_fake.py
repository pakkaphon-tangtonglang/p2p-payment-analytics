"""A small serving bundle whose answers can be worked out by hand (test_serving, test_api).

L0 Cox: eta = -2 (vendor_slow_rate), cumulative hazard 0.01 per day in both categories.
L1 log-normal: eta = log 40 + 0.5 gr_lag_vs_vendor + 0.2 after-GR, sigma = 1.
L2 Weibull: eta = log 30 + 0.3 [IR on a Thursday], rho = 2.
History (E6): at every landmark both categories share CATEGORY_CURVE; at L0 vendor V1 has
its own V1_CURVE.
"""

import math

from p2p.ml.serving import AFTER_GR, BASELINE_DAYS, BEFORE_GR, Bundle

VENDOR_LAG_DAYS = 10.0
GR_PRIOR_DAYS = 5.0
CATEGORY_CURVE = {"p_paid": [0.2, 0.5, 0.7], "median_days": 60.0, "n_items": 1000}
V1_CURVE = {"p_paid": [0.05, 0.1, 0.3], "median_days": None, "n_items": 40}
CATEGORIES = {BEFORE_GR: CATEGORY_CURVE, AFTER_GR: CATEGORY_CURVE}
KNOWN_LEVELS = {
    "spend_area": ["(missing)", "Packaging", "Sales"],
    "document_type": ["Standard PO"],
    "company": ["companyID_0000"],
}


def fake_bundle() -> Bundle:
    linear = [0.01 * day for day in range(BASELINE_DAYS)]
    return Bundle.model_validate(
        {
            "trained_until": "2018-10-11",
            "slow_prior": 0.25,
            "gr_lag_prior": math.log1p(GR_PRIOR_DAYS),
            "p75_days": {BEFORE_GR: 112.0, AFTER_GR: 129.0},
            "p90_days": {BEFORE_GR: 134.0, AFTER_GR: 180.0},
            "vendors": {"V1": {"slow_rate": 0.6, "mean_log_gr_lag": math.log1p(VENDOR_LAG_DAYS)}},
            "known_levels": KNOWN_LEVELS,
            "models": {
                "L0": {
                    "landmark": "L0",
                    "family": "cox",
                    "columns": [
                        {"name": "vendor_slow_rate", "source": "vendor_slow_rate", "kind": "value"},
                        {"name": "log_value", "source": "log_value", "kind": "value"},
                    ],
                    "coefficients": [-2.0, 0.0],
                    "train_means": [0.25, 5.0],
                    "intercept": 0.0,
                    "baseline_cumhaz": {BEFORE_GR: linear, AFTER_GR: linear},
                    "alarm_threshold": 1.0,
                    "interval_lo": 0.1,
                    "interval_hi": 0.9,
                    "vendor_curves": {"V1": V1_CURVE},
                    "category_curves": CATEGORIES,
                },
                "L1": {
                    "landmark": "L1",
                    "family": "lognormal",
                    "columns": [
                        {"name": "gr_lag_vs_vendor", "source": "gr_lag_vs_vendor", "kind": "value"},
                        {"name": "is_after_gr", "source": "item_category", "kind": "after_gr"},
                    ],
                    "coefficients": [0.5, 0.2],
                    "train_means": [0.0, 0.1],
                    "intercept": math.log(40.0),
                    "log_scale": 0.0,
                    "alarm_threshold": 0.5,
                    "interval_lo": 0.1,
                    "interval_hi": None,
                    "category_curves": CATEGORIES,
                },
                "L2": {
                    "landmark": "L2",
                    "family": "weibull",
                    "columns": [
                        {
                            "name": "ir_weekday=3",
                            "source": "ir_weekday",
                            "kind": "dummy",
                            "level": "3",
                        }
                    ],
                    "coefficients": [0.3],
                    "train_means": [0.2],
                    "intercept": math.log(30.0),
                    "log_scale": math.log(2.0),
                    "alarm_threshold": 0.9,
                    "interval_lo": 0.1,
                    "interval_hi": 0.9,
                    "category_curves": CATEGORIES,
                },
            },
        }
    )


def request(**changes: object) -> dict[str, object]:
    """A valid L0 request for an unknown vendor; keyword arguments replace fields."""
    body: dict[str, object] = {
        "landmark": "L0",
        "item_category": BEFORE_GR,
        "vendor": "unknown vendor",
        "document_type": "Standard PO",
        "company": "companyID_0000",
        "value_eur": 100.0,
        "po_items": 1,
        "days_create_to_landmark": 0.0,
    }
    body.update(changes)
    return body
