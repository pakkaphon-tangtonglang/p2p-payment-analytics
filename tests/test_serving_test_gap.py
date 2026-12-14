"""serving_test_gap scores the test "as deployed": its inputs must be what the API computes."""

import math

import numpy as np
import pandas as pd
import pytest

from p2p.ml.serving import AFTER_GR, BEFORE_GR, PoState, encode_state, predict, raw_features
from p2p.ml.serving_test_gap import as_deployed, bundle_prediction, design_matrix
from tests.serving_fake import fake_bundle, request

GR_DAYS = 5.0


def l1_state(vendor: str, category: str) -> PoState:
    return PoState.model_validate(
        request(
            landmark="L1",
            vendor=vendor,
            item_category=category,
            days_create_to_landmark=GR_DAYS,
            days_create_to_gr=GR_DAYS,
        )
    )


def test_as_deployed_inputs_encode_like_a_request() -> None:
    bundle = fake_bundle()
    model = bundle.models["L1"]
    states = [l1_state("V1", BEFORE_GR), l1_state("new vendor", AFTER_GR)]
    # what the main test had: vendor history as of the item, here deliberately different
    tested = pd.DataFrame(
        {
            "vendor": [s.vendor for s in states],
            "item_category": [s.item_category for s in states],
            "vendor_slow_rate": [0.9, 0.9],
            "gr_lag_vs_vendor": [0.7, 0.7],
        }
    )
    own_lag = pd.Series([math.log1p(GR_DAYS)] * 2)
    deployed = design_matrix(model, as_deployed(tested, bundle, own_lag))
    served = np.vstack([encode_state(model, raw_features(s, bundle)) for s in states])
    np.testing.assert_allclose(deployed, served)


def test_bundle_prediction_matches_predict() -> None:
    bundle = fake_bundle()
    state = l1_state("V1", BEFORE_GR)
    raw = pd.DataFrame([raw_features(state, bundle)])
    batch = bundle_prediction(bundle.models["L1"], raw)
    single = predict(state, bundle)
    assert list(batch.p_paid[0]) == pytest.approx(
        [single.p_paid_30, single.p_paid_60, single.p_paid_90]
    )
    assert batch.median[0] == single.median_days


def test_l2_without_a_goods_receipt_has_no_gr_gap_as_in_serving() -> None:
    bundle = fake_bundle()
    states = [
        PoState.model_validate(
            request(landmark="L2", vendor="V1", ir_weekday=3, days_create_to_landmark=20.0)
        ),  # IR before GR: no GR by the landmark
        PoState.model_validate(
            request(
                landmark="L2",
                vendor="V1",
                ir_weekday=3,
                days_create_to_landmark=20.0,
                days_create_to_gr=GR_DAYS,
            )
        ),
    ]
    tested = pd.DataFrame(
        {
            "vendor": ["V1", "V1"],
            "item_category": [BEFORE_GR, BEFORE_GR],
            "vendor_slow_rate": [0.9, 0.9],
            "gr_lag_vs_vendor": [0.0, 0.7],
            "ir_before_gr": [1.0, 0.0],
        }
    )
    own_lag = pd.Series([math.log1p(99.0), math.log1p(GR_DAYS)])  # a later GR must not count
    deployed = as_deployed(tested, bundle, own_lag)
    served = [raw_features(s, bundle) for s in states]
    assert deployed["gr_lag_vs_vendor"].tolist() == pytest.approx(
        [float(r["gr_lag_vs_vendor"]) for r in served]
    )
    assert deployed["vendor_slow_rate"].tolist() == pytest.approx(
        [float(r["vendor_slow_rate"]) for r in served]
    )
