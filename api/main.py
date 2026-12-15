"""Model-serving API for the landmark payment-time models.

POST /predict: one 3-way PO item at its landmark -> P(paid within 30/60/90 days), median and
80% interval (only within 90 days, DECISIONS B10), P(slow), the alarm, the top reasons and
any worklist rule hits. GET /health: what the loaded bundle was trained on.

The bundle is written by `python -m p2p.ml.serving_build`; set P2P_BUNDLE to read another
file. Run locally from the project root:
    uvicorn api.main:app --reload
"""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from p2p.ml.serving import Bundle, PoState, Prediction, predict

# found from this file, so the server works whatever folder it is started from
DEFAULT_BUNDLE = Path(__file__).resolve().parent.parent / "models" / "serving_bundle.json"


@lru_cache(maxsize=1)
def load_bundle() -> Bundle:
    path = Path(os.environ.get("P2P_BUNDLE", str(DEFAULT_BUNDLE)))
    return Bundle.model_validate_json(path.read_text(encoding="utf-8"))


BundleDep = Annotated[Bundle, Depends(load_bundle)]


class LoadBundleAtStart:
    """Lifespan: a missing or broken bundle stops the server start, not the first request."""

    async def __aenter__(self) -> None:
        load_bundle()

    async def __aexit__(self, *_: object) -> None:
        return None


def lifespan(_: FastAPI) -> LoadBundleAtStart:
    return LoadBundleAtStart()


app = FastAPI(
    lifespan=lifespan,
    title="P2P payment-time API",
    version="1.0.0",
    description=(
        "BPI Challenge 2019 purchase-to-pay: when will a 3-way PO item be paid, and is it "
        "likely to be slower than usual? Trained on items created before 2018-10-11."
    ),
)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    """422 without the rejected input: NaN cannot be written as JSON (it gave a 500), and a
    long field would be sent back whole."""
    detail = [
        {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


class Health(BaseModel):
    status: str
    trained_until: str
    bundle_sha256: str  # of the loaded bundle's JSON: tells which bundle is live
    landmarks: dict[str, str]
    known_vendors: int


@app.get("/health")
def health(bundle: BundleDep) -> Health:
    return Health(
        status="ok",
        trained_until=bundle.trained_until,
        bundle_sha256=hashlib.sha256(bundle.model_dump_json().encode()).hexdigest(),
        landmarks={name: model.family for name, model in bundle.models.items()},
        known_vendors=len(bundle.vendors),
    )


@app.post("/predict")
def predict_item(state: PoState, bundle: BundleDep) -> Prediction:
    return predict(state, bundle)
