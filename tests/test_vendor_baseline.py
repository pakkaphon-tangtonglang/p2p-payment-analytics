"""vendor_km_predict: a vendor with enough history gets its own curve, others their category's."""

import numpy as np
import pandas as pd
import pytest

from p2p.ml.vendor_baseline import vendor_km_predict

CAT = "3-way match, invoice before GR"


def _train() -> pd.DataFrame:
    fast = pd.DataFrame({"vendor": "fast", "t": [5.0] * 4, "event": True})
    slow = pd.DataFrame({"vendor": "slow", "t": [80.0] * 4, "event": True})
    rare = pd.DataFrame({"vendor": "rare", "t": [40.0], "event": True})
    return pd.concat([fast, slow, rare], ignore_index=True).assign(item_category=CAT)


def test_own_curve_for_known_vendors_and_category_curve_otherwise() -> None:
    evaluate = pd.DataFrame({"vendor": ["fast", "slow", "rare", "new"], "item_category": CAT})
    prediction = vendor_km_predict(_train(), evaluate, min_items=4)
    # horizons 30/60/90: fast paid by 30, slow only by 90
    assert prediction.p_paid[0].tolist() == [1.0, 1.0, 1.0]
    assert prediction.p_paid[1].tolist() == [0.0, 0.0, 1.0]
    assert prediction.median[:2].tolist() == [5.0, 80.0]
    # rare (1 item) and new share the category curve over all 9 train items (40 < 60)
    np.testing.assert_allclose(prediction.p_paid[2], [4 / 9, 5 / 9, 1.0])
    np.testing.assert_allclose(prediction.p_paid[3], prediction.p_paid[2])


def test_unknown_category_and_vendor_is_refused() -> None:
    evaluate = pd.DataFrame({"vendor": ["new"], "item_category": ["consignment"]})
    with pytest.raises(ValueError, match="neither"):
        vendor_km_predict(_train(), evaluate, min_items=4)


def test_serving_history_matches_the_report_baseline() -> None:
    from p2p.ml.serving import AFTER_GR, BEFORE_GR, LandmarkModel, PoState, history
    from p2p.ml.serving_build import serving_curve
    from p2p.ml.vendor_baseline import history_curves
    from tests.serving_fake import fake_bundle, request

    train = pd.concat(
        [_train(), _train().assign(item_category=AFTER_GR, t=lambda f: f["t"] + 1.0)],
        ignore_index=True,
    ).replace({CAT: BEFORE_GR})
    vendors, categories = history_curves(train, min_items=4)
    model = LandmarkModel.model_validate(
        fake_bundle().models["L0"].model_dump()
        | {
            "vendor_curves": {v: serving_curve(c) for v, c in vendors.items()},
            "category_curves": {k: serving_curve(c) for k, c in categories.items()},
        }
    )
    evaluate = pd.DataFrame(
        {"vendor": ["fast", "slow", "rare", "new"], "item_category": [BEFORE_GR, AFTER_GR] * 2}
    )
    offline = vendor_km_predict(train, evaluate, min_items=4)
    for i, (vendor, category) in enumerate(
        zip(evaluate["vendor"], evaluate["item_category"], strict=True)
    ):
        served = history(
            PoState.model_validate(request(vendor=vendor, item_category=category)), model
        )
        assert [served.p_paid_30, served.p_paid_60, served.p_paid_90] == offline.p_paid[i].tolist()
        expected = offline.median[i]
        assert served.median_days == (expected if expected <= 90.0 else None)
