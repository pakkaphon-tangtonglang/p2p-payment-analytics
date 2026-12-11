"""Train/serve parity: a request built from a training row must encode to the same model
inputs as training did. serving_build runs this before it writes the bundle.

Vendor-history columns are skipped on purpose: training reads the vendor's history as of
each item, serving as of T (one table for every request).
"""

from collections.abc import Hashable, Mapping

import numpy as np
import pandas as pd

from p2p.ml.landmark_models import encode, fit_encoder
from p2p.ml.serving import Bundle, PoState, encode_state, raw_features

AS_OF_T_COLUMNS = {"vendor_slow_rate", "gr_lag_vs_vendor"}
SAMPLE_ROWS = 3000
SEED = 1
LANDMARK_DAY = 5.0  # any value: the timing fields do not change the encoded inputs
GR_DAY = 2.0
TOLERANCE = 1e-9
FLAGS = ("has_requisition", "from_srm", "order_confirmed", "approval_changed", "has_ses")
COUNTS = ("quantity_changes", "price_changes")


MISSING = {"nan", "<NA>", "None", "NaT"}


def _number(row: Mapping[Hashable, object], key: str) -> float:
    text = str(row.get(key, 0.0))
    return 0.0 if text in MISSING else float(text)


def request_from_row(row: Mapping[Hashable, object], landmark: str) -> PoState:
    """The request a caller would send for this training row."""
    gr_seen = landmark == "L1" or (landmark == "L2" and _number(row, "ir_before_gr") == 0.0)
    body: dict[str, object] = {
        "landmark": landmark,
        "item_category": row["item_category"],
        "vendor": str(row["vendor"]),
        "document_type": str(row["document_type"]),
        "company": str(row["company"]),
        "spend_area": str(row["spend_area"]),
        "value_eur": float(np.expm1(_number(row, "log_value"))),
        "po_items": int(_number(row, "po_items")),
        "days_create_to_landmark": 0.0 if landmark == "L0" else LANDMARK_DAY,
        "days_create_to_gr": (LANDMARK_DAY if landmark == "L1" else GR_DAY) if gr_seen else None,
        "ir_weekday": int(_number(row, "ir_weekday")) if landmark == "L2" else None,
        **{flag: _number(row, flag) > 0 for flag in FLAGS},
        **{count: int(_number(row, count)) for count in COUNTS},
    }
    return PoState.model_validate(body)


def parity_mismatches(bundle: Bundle, raw: pd.DataFrame, landmark: str) -> dict[str, int]:
    """Per model column: sampled rows whose serving input differs from the training input."""
    model = bundle.models[landmark]
    sample = raw.sample(min(SAMPLE_ROWS, len(raw)), random_state=SEED).reset_index(drop=True)
    trained = encode(fit_encoder(raw, landmark), sample)
    checked = [
        (j, column.name)
        for j, column in enumerate(model.columns)
        if column.name not in AS_OF_T_COLUMNS and column.kind != "after_gr"
    ]
    expected = trained[[name for _, name in checked]].to_numpy(dtype=np.float64)
    mismatches: dict[str, int] = {}
    for i, row in enumerate(sample.to_dict("records")):
        served = encode_state(model, raw_features(request_from_row(row, landmark), bundle))
        for k, (j, name) in enumerate(checked):
            if abs(served[j] - expected[i, k]) > TOLERANCE:
                mismatches[name] = mismatches.get(name, 0) + 1
    return mismatches


def check_parity(bundle: Bundle, raw: pd.DataFrame, landmark: str) -> None:
    mismatches = parity_mismatches(bundle, raw, landmark)
    if mismatches:
        msg = f"{landmark}: serving encodes training rows differently: {mismatches}"
        raise ValueError(msg)
