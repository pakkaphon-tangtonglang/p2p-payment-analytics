"""serving_parity: catches a serving encoding that differs from training (synthetic rows)."""

import numpy as np
import pandas as pd
import pytest

from p2p.ml import features as ft
from p2p.ml.landmark_models import fit_encoder
from p2p.ml.serving import (
    BASELINE_DAYS,
    BEFORE_GR,
    Bundle,
    LandmarkModel,
    PoState,
    VendorHistory,
    raw_features,
)
from p2p.ml.serving_build import bundle_columns_from
from p2p.ml.serving_parity import check_parity, parity_mismatches
from tests.serving_fake import CATEGORIES, fake_bundle, request

N = 400


def raw_l0() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "case_id": [f"c{i}" for i in range(N)],
            "purchasing_document": [f"p{i // 3}" for i in range(N)],
            "item_category": BEFORE_GR,
            "t": rng.uniform(1, 100, N),
            "event": 1,
            "vendor": rng.choice(["V1", "V2", "V3"], N),
            "vendor_slow_rate": rng.uniform(0, 1, N),
            "document_type": rng.choice(["Standard PO", "Framework order"], N, p=[0.8, 0.2]),
            "spend_area": rng.choice(["Packaging", "Sales", "(missing)"], N),
            "company": "companyID_0000",
            "log_value": rng.uniform(0, 10, N),
            "po_items": rng.integers(1, 20, N),
            "has_requisition": rng.integers(0, 2, N).astype(float),
            "from_srm": rng.integers(0, 2, N).astype(float),
        }
    )


def bundle_for(raw: pd.DataFrame, break_level: bool = False) -> Bundle:
    encoder = fit_encoder(raw, "L0")
    columns = bundle_columns_from(encoder.columns)
    if break_level:  # a serving-side bug: the dummy compares against the wrong text
        for column in columns:
            if column["kind"] == "dummy":
                column["level"] = column["level"].lower()
    zeros = [0.0] * len(columns)
    model = LandmarkModel.model_validate(
        {
            "landmark": "L0",
            "family": "cox",
            "columns": columns,
            "coefficients": zeros,
            "train_means": zeros,
            "intercept": 0.0,
            "baseline_cumhaz": {
                category: [0.0] * BASELINE_DAYS for category in fake_bundle().p75_days
            },
            "alarm_threshold": 1.0,
            "interval_lo": 0.1,
            "interval_hi": 0.9,
            "category_curves": CATEGORIES,
        }
    )
    return fake_bundle().model_copy(update={"models": {"L0": model}})


def test_matching_encoding_passes() -> None:
    raw = raw_l0()
    assert parity_mismatches(bundle_for(raw), raw, "L0") == {}


def test_a_serving_encoding_bug_is_caught() -> None:
    raw = raw_l0()
    with pytest.raises(ValueError, match="encodes training rows differently"):
        check_parity(bundle_for(raw, break_level=True), raw, "L0")


def test_gr_lag_vs_vendor_is_computed_as_in_training() -> None:
    """The parity check skips gr_lag_vs_vendor (vendor history as of T vs as of each item), so
    check the formula itself: with the same vendor norm, serving must give training's value."""
    rows = [
        ("1_1", "Create Purchase Order Item", "2018-03-01T09:00:00Z"),
        ("1_1", "Record Goods Receipt", "2018-03-10T21:00:00Z"),  # 9.5 days
        ("2_1", "Create Purchase Order Item", "2018-04-01T09:00:00Z"),
        ("2_1", "Record Goods Receipt", "2018-04-04T09:00:00Z"),  # 3 days, v1 seen once before
        ("2_1", "Record Invoice Receipt", "2018-04-05T09:00:00Z"),
        ("3_1", "Create Purchase Order Item", "2018-04-01T09:00:00Z"),
        ("3_1", "Record Invoice Receipt", "2018-04-02T09:00:00Z"),  # L2 with no GR yet
    ]
    events = pd.DataFrame(rows, columns=["case_id", "activity", "timestamp"])
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    events["event_seq"] = np.arange(len(events))
    events["purchasing_document"] = events["case_id"].str.split("_").str[0]
    events = events.assign(
        vendor="v1",
        item_category=BEFORE_GR,
        document_type="Standard PO",
        spend_area="Sales",
        company="companyID_0000",
        net_worth_eur=100.0,
    )
    prior = 1.5
    smooth = ft.GR_LAG_SMOOTHING
    # the vendor norm training uses, as of the landmark: v1's earlier GRs pulled to the prior
    # (at 2_1's GR only 1_1's; at 2_1's invoice its own GR is known too)
    at_gr = (np.log1p(9.5) + smooth * prior) / (1 + smooth)
    at_ir = (np.log1p(9.5) + np.log1p(3.0) + smooth * prior) / (2 + smooth)
    cases = [("L1", "2_1", 3.0, at_gr), ("L2", "2_1", 3.0, at_ir), ("L2", "3_1", None, at_ir)]
    for landmark, case_id, gr_days, norm in cases:
        bundle = fake_bundle().model_copy(
            update={
                "gr_lag_prior": prior,
                "vendors": {"v1": VendorHistory(slow_rate=0.5, mean_log_gr_lag=norm)},
            }
        )
        trained = ft.landmark_features(events, landmark, prior).set_index("case_id")
        body = request(
            landmark=landmark,
            vendor="v1",
            days_create_to_landmark=gr_days if landmark == "L1" else 4.0,
            days_create_to_gr=gr_days,
            ir_weekday=3 if landmark == "L2" else None,
        )
        served = raw_features(PoState.model_validate(body), bundle)
        expected = float(trained.loc[case_id, "gr_lag_vs_vendor"])
        assert served["gr_lag_vs_vendor"] == pytest.approx(expected, abs=1e-12), (landmark, case_id)
