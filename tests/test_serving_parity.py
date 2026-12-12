"""serving_parity: catches a serving encoding that differs from training (synthetic rows)."""

import numpy as np
import pandas as pd
import pytest

from p2p.ml.landmark_models import fit_encoder
from p2p.ml.serving import BASELINE_DAYS, BEFORE_GR, Bundle, LandmarkModel
from p2p.ml.serving_build import bundle_columns_from
from p2p.ml.serving_parity import check_parity, parity_mismatches
from tests.serving_fake import CATEGORIES, fake_bundle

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
