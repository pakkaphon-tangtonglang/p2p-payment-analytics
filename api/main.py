"""Model-serving API for the landmark payment-time models.

POST /predict: one 3-way PO item at its landmark -> P(paid within 30/60/90 days), median and
80% interval (only within 90 days, DECISIONS B10), P(slow), the alarm, the top reasons and
any worklist rule hits. GET /health: what the loaded bundle was trained on.

The bundle is written by `python -m p2p.ml.serving_build`; set P2P_BUNDLE to read another
file. Run locally from the project root:
    uvicorn api.main:app --reload
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from p2p.ml.serving import Bundle, PoState, Prediction, predict

DEFAULT_BUNDLE = Path("models/serving_bundle.json")


@lru_cache(maxsize=1)
def load_bundle() -> Bundle:
    path = Path(os.environ.get("P2P_BUNDLE", str(DEFAULT_BUNDLE)))
    return Bundle.model_validate_json(path.read_text(encoding="utf-8"))


BundleDep = Annotated[Bundle, Depends(load_bundle)]

app = FastAPI(
    title="P2P payment-time API",
    version="1.0.0",
    description=(
        "BPI Challenge 2019 purchase-to-pay: when will a 3-way PO item be paid, and is it "
        "likely to be slower than usual? Trained on items created before 2018-10-11."
    ),
)


class Health(BaseModel):
    status: str
    trained_until: str
    landmarks: dict[str, str]
    known_vendors: int


@app.get("/health")
def health(bundle: BundleDep) -> Health:
    return Health(
        status="ok",
        trained_until=bundle.trained_until,
        landmarks={name: model.family for name, model in bundle.models.items()},
        known_vendors=len(bundle.vendors),
    )


@app.post("/predict")
def predict_item(state: PoState, bundle: BundleDep) -> Prediction:
    return predict(state, bundle)
