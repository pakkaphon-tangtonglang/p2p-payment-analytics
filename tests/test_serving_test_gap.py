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
