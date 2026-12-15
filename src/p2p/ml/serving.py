"""Serving: the selected landmark models as plain numbers, and one prediction from them.

Cox and AFT are linear in their features, so a fitted model is its coefficients plus a
baseline: Cox keeps its cumulative hazard per category on whole days, AFT its family and
scale. The API reads this bundle with numpy only, no survival library at serving time.
serving_build.py writes the bundle and checks it reproduces the fitted models' predictions.

Answers follow decision log B10: P(paid within 30/60/90 days of the landmark), and a median
or interval bound only when it falls within 90 days. P(slow) = P(still unpaid on the
category's P75 day), the alarm's probability (alarms.py); the alarm uses the threshold tuned
on fold 2 (E3). Reasons = coefficient x (value - train mean): exact SHAP values of the
linear predictor when features are treated as independent.

`history` comes first (E6): the vendor's own Kaplan-Meier curve on the train set (vendors with
enough items; others their category's curve), which beats the selected models on the
selection folds (reports/vendor_baseline_folds.md). The model block stays for its reasons.
"""

import math
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import ndtr

FloatArray = npt.NDArray[np.float64]

Landmark = Literal["L0", "L1", "L2"]
Family = Literal["cox", "weibull", "lognormal", "loglogistic"]
BEFORE_GR = "3-way match, invoice before GR"
AFTER_GR = "3-way match, invoice after GR"
ThreeWay = Literal["3-way match, invoice before GR", "3-way match, invoice after GR"]

BASELINE_DAYS = 366  # Cox cumulative hazard kept for whole days 0..365
ANSWER_DAYS = np.arange(0.0, 91.0)  # B10: whole days 0..90
HORIZONS = (30, 60, 90)
N_REASONS = 3
RULE_DAYS = 7.0  # D1: rules a and b
MISSING_SPEND_AREA = "(missing)"
MAX_TEXT = 200  # longest accepted text field
# Upper bounds well above anything in the log (max 29M EUR, 429 items in a PO, 25 quantity
# changes): larger values are typing errors and gave answers like "paid in 1 day".
MAX_VALUE_EUR = 1e9
MAX_PO_ITEMS = 10_000
MAX_CHANGES = 1_000
MAX_DAYS = 3650.0  # ten years
LEVEL_KINDS = ("dummy", "after_gr")  # 0/1 columns: a 0 is "does not have this level"
LEVEL_SOURCES = ("spend_area", "document_type", "company")  # categorical request fields
# every key raw_features returns: a model column must read one of these
RAW_SOURCES = (
    "vendor_slow_rate",
    "log_value",
    "po_items",
    "has_requisition",
    "from_srm",
    "order_confirmed",
    "approval_changed",
    "has_ses",
    "quantity_changes",
    "price_changes",
    "gr_lag_vs_vendor",
    "ir_before_gr",
    "spend_area",
    "document_type",
    "company",
    "ir_weekday",
    "item_category",
)


class Column(BaseModel):
    """One model input. kind: value / log1p of a raw feature, a 0/1 dummy for `level`, or
    the after-GR category flag (AFT has no strata)."""

    name: str
    source: str
    kind: Literal["value", "log1p", "dummy", "after_gr"]
    level: str = ""


class HistoryCurve(BaseModel):
    """A Kaplan-Meier curve read at HORIZONS (vendor_baseline.history_curves)."""

    p_paid: list[float]  # P(paid within 30 / 60 / 90 days of the landmark)
    median_days: float | None  # None: after day 90 or never reached (B10)
    n_items: int = Field(ge=1)

    @model_validator(mode="after")
    def _valid(self) -> Self:
        if len(self.p_paid) != len(HORIZONS) or not all(0.0 <= p <= 1.0 for p in self.p_paid):
            msg = f"a history curve needs {len(HORIZONS)} probabilities in [0, 1]"
            raise ValueError(msg)
        if any(b < a for a, b in zip(self.p_paid, self.p_paid[1:], strict=False)):
            msg = "a history curve must not fall with time"
            raise ValueError(msg)
        return self


class LandmarkModel(BaseModel):
    landmark: Landmark
    family: Family
    columns: list[Column]
    coefficients: list[float]
    train_means: list[float]
    intercept: float  # Cox: minus lifelines' centering offset; AFT: location intercept
    log_scale: float = 0.0  # AFT: log of rho / sigma / beta (one value, no covariates)
    baseline_cumhaz: dict[str, list[float]] = Field(default_factory=dict)  # Cox only
    alarm_threshold: float
    interval_lo: float  # conformal CDF levels of the 80% interval (intervals.py)
    interval_hi: float | None  # None: the interval stays open above
    vendor_curves: dict[str, HistoryCurve] = Field(default_factory=dict)
    category_curves: dict[str, HistoryCurve]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        n = len(self.columns)
        if len(self.coefficients) != n or len(self.train_means) != n:
            msg = f"{self.landmark}: {n} columns but a different number of coefficients"
            raise ValueError(msg)
        if self.family == "cox" and set(self.baseline_cumhaz) != {BEFORE_GR, AFTER_GR}:
            msg = f"{self.landmark}: Cox needs one baseline per 3-way category"
            raise ValueError(msg)
        if set(self.category_curves) != {BEFORE_GR, AFTER_GR}:
            msg = f"{self.landmark}: history needs one curve per 3-way category"
            raise ValueError(msg)
        if any(len(curve) != BASELINE_DAYS for curve in self.baseline_cumhaz.values()):
            msg = f"{self.landmark}: a baseline is not on days 0..{BASELINE_DAYS - 1}"
            raise ValueError(msg)
        return self


class VendorHistory(BaseModel):
    slow_rate: float  # smoothed slow share of its items labelled before the cutoff
    mean_log_gr_lag: float  # smoothed mean log1p(days Create -> first GR) before the cutoff


class Bundle(BaseModel):
    trained_until: str
    slow_prior: float  # a vendor with no history
    gr_lag_prior: float
    p75_days: dict[str, float]
    p90_days: dict[str, float]
    vendors: dict[str, VendorHistory]
    # every level of LEVEL_SOURCES seen in training: an unseen one counts as the reference
    # (as rare levels do in training), and the answer says so
    known_levels: dict[str, list[str]]
    models: dict[str, LandmarkModel]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        """A bundle that cannot answer every request fails here, at server start, not as a 500
        on the first request that needs the missing part."""
        problems: list[str] = []
        if set(self.models) != {"L0", "L1", "L2"}:
            problems.append(f"models must be L0, L1 and L2, got {sorted(self.models)}")
        problems += [
            f"models[{key}] holds the {model.landmark} model"
            for key, model in self.models.items()
            if model.landmark != key
        ]
        for name, days in (("p75_days", self.p75_days), ("p90_days", self.p90_days)):
            if set(days) != {BEFORE_GR, AFTER_GR}:
                problems.append(f"{name} needs both 3-way categories")
        missing_levels = set(LEVEL_SOURCES) - set(self.known_levels)
        if missing_levels:
            problems.append(f"known_levels lacks {sorted(missing_levels)}")
        problems += [
            f"{key}: column {column.name} reads unknown input {column.source}"
            for key, model in self.models.items()
            for column in model.columns
            if column.source not in RAW_SOURCES
        ]
        if problems:
            raise ValueError("; ".join(problems))
        return self


class PoState(BaseModel):
    """A 3-way PO item at its landmark (L0 Create, L1 first GR, L2 first IR), plus optional
    facts about today for the worklist rules. Unknown fields, NaN / infinity and facts that
    contradict the landmark are refused (422), never silently dropped or used."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_max_length=MAX_TEXT)

    landmark: Landmark
    item_category: ThreeWay
    vendor: str = Field(min_length=1)
    document_type: str | None = Field(default=None, description="None: the most common type")
    company: str | None = Field(default=None, description="None: the most common company")
    spend_area: str = MISSING_SPEND_AREA
    value_eur: float = Field(ge=0, le=MAX_VALUE_EUR)
    po_items: int = Field(
        strict=True, ge=1, le=MAX_PO_ITEMS, description="items of the PO by the landmark"
    )
    days_create_to_landmark: float = Field(ge=0, le=MAX_DAYS, description="0 at L0")
    has_requisition: bool = Field(default=False, strict=True)
    from_srm: bool = Field(default=False, strict=True)
    order_confirmed: bool = Field(default=False, strict=True)
    approval_changed: bool = Field(default=False, strict=True)
    has_ses: bool = Field(default=False, strict=True)
    quantity_changes: int = Field(default=0, strict=True, ge=0, le=MAX_CHANGES)
    price_changes: int = Field(default=0, strict=True, ge=0, le=MAX_CHANGES)
    days_create_to_gr: float | None = Field(
        default=None, ge=0, le=MAX_DAYS, description="None: no goods receipt by the landmark"
    )
    ir_weekday: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        le=6,
        description="L2: weekday of the IR, Amsterdam, 0 = Monday",
    )
    days_open_today: float | None = Field(default=None, ge=0, le=MAX_DAYS, description="rule d")
    days_ir_without_gr_today: float | None = Field(
        default=None, ge=0, le=MAX_DAYS, description="rule a"
    )
    days_gr_with_block_today: float | None = Field(
        default=None, ge=0, le=MAX_DAYS, description="rule b: GR after an earlier IR, block on"
    )

    @model_validator(mode="after")
    def _landmark_facts(self) -> Self:
        if self.landmark == "L0" and self.days_create_to_landmark != 0:
            msg = "L0 is the Create itself: days_create_to_landmark must be 0"
            raise ValueError(msg)
        if self.landmark == "L1" and self.days_create_to_gr is None:
            msg = "L1 is the first goods receipt: days_create_to_gr is required"
            raise ValueError(msg)
        if self.landmark == "L2" and self.ir_weekday is None:
            msg = "L2 is the first invoice receipt: ir_weekday is required"
            raise ValueError(msg)
        gr = self.days_create_to_gr
        if self.landmark == "L0" and gr is not None:
            msg = "L0 is the Create: there is no goods receipt yet (days_create_to_gr = null)"
            raise ValueError(msg)
        if self.landmark == "L1" and gr is not None and gr != self.days_create_to_landmark:
            msg = "L1 is the first goods receipt: days_create_to_gr = days_create_to_landmark"
            raise ValueError(msg)
        if self.landmark == "L2" and gr is not None and gr > self.days_create_to_landmark:
            msg = "L2: a goods receipt after the invoice had not happened yet: send null"
            raise ValueError(msg)
        if self.landmark != "L2" and self.ir_weekday is not None:
            msg = "ir_weekday is an L2 input (the first invoice receipt): send null at L0 / L1"
            raise ValueError(msg)
        before_gr_rules = (self.days_ir_without_gr_today, self.days_gr_with_block_today)
        if self.item_category == AFTER_GR and any(v is not None for v in before_gr_rules):
            msg = "rules a and b are for invoice-before-GR items: send null for this category"
            raise ValueError(msg)
        if gr is not None and self.days_ir_without_gr_today is not None:
            msg = "the goods receipt is there: days_ir_without_gr_today (rule a) must be null"
            raise ValueError(msg)
        today = self.days_open_today
        if today is not None and today < self.days_create_to_landmark:
            msg = "days_open_today is before the landmark: today cannot be earlier"
            raise ValueError(msg)
        if today is not None and any(v is not None and v > today for v in before_gr_rules):
            msg = "an invoice or a goods receipt cannot be older than the item (days_open_today)"
            raise ValueError(msg)
        return self


class Reason(BaseModel):
    feature: str
    value: float = Field(description="the model input; for a yes/no input 1 = yes, 0 = no")
    effect: Literal["sooner", "later"]


class History(BaseModel):
    source: Literal["vendor", "category"]
    n_items: int
    p_paid_30: float
    p_paid_60: float
    p_paid_90: float
    median_days: float | None  # None: after day 90 (B10)


class Prediction(BaseModel):
    landmark: Landmark
    history: History  # the first answer (E6)
    model: Family
    p_paid_30: float
    p_paid_60: float
    p_paid_90: float
    median_days: float | None  # None: after day 90 (B10)
    interval_low_days: float | None  # None: after day 90
    interval_high_days: float | None  # None: open above 90
    p_slow: float
    slow_day: float  # the category's P75, in days from Create
    alarm: bool | None  # None: the tuned threshold is 1.0, so the alarm can never fire (L0)
    reasons: list[Reason]
    rule_hits: list[str]
    notes: list[str]  # what the answer could not use, e.g. a vendor with no history


def raw_features(state: PoState, bundle: Bundle) -> dict[str, float | str]:
    """The landmark features of landmark_models / features.py, from one request."""
    known = bundle.vendors.get(state.vendor)
    slow_rate = bundle.slow_prior if known is None else known.slow_rate
    vendor_lag = bundle.gr_lag_prior if known is None else known.mean_log_gr_lag
    gr_days = state.days_create_to_gr
    gr_gap = 0.0 if gr_days is None else math.log1p(gr_days) - vendor_lag
    return {
        "vendor_slow_rate": slow_rate,
        "log_value": float(np.log1p(state.value_eur)),
        "po_items": float(state.po_items),
        "has_requisition": float(state.has_requisition),
        "from_srm": float(state.from_srm),
        "order_confirmed": float(state.order_confirmed),
        "approval_changed": float(state.approval_changed),
        "has_ses": float(state.has_ses),
        "quantity_changes": float(state.quantity_changes),
        "price_changes": float(state.price_changes),
        "gr_lag_vs_vendor": gr_gap,
        "ir_before_gr": float(gr_days is None),
        "spend_area": state.spend_area,
        "document_type": state.document_type or "",
        "company": state.company or "",
        "ir_weekday": "" if state.ir_weekday is None else str(state.ir_weekday),
        "item_category": state.item_category,
    }


def encode_state(model: LandmarkModel, raw: dict[str, float | str]) -> FloatArray:
    values: list[float] = []
    for column in model.columns:
        value = raw[column.source]
        if column.kind == "dummy":
            values.append(float(str(value) == column.level))
        elif column.kind == "after_gr":
            values.append(float(value == AFTER_GR))
        elif column.kind == "log1p":
            values.append(float(np.log1p(float(value))))
        else:
            values.append(float(value))
    return np.array(values, dtype=np.float64)


def survival(model: LandmarkModel, eta: float, category: str, days: FloatArray) -> FloatArray:
    """S(days | x) at the landmark; `eta` = coefficients . x + intercept."""
    if model.family == "cox":
        curve = np.asarray(model.baseline_cumhaz[category], dtype=np.float64)
        index = np.clip(np.rint(days), 0, BASELINE_DAYS - 1).astype(np.int64)
        return np.asarray(np.exp(-curve[index] * np.exp(eta)), dtype=np.float64)
    shape = float(np.exp(model.log_scale))
    t = np.maximum(days, 1e-12)
    if model.family == "weibull":
        result = np.exp(-((t / np.exp(eta)) ** shape))
    elif model.family == "lognormal":
        result = 1.0 - ndtr((np.log(t) - eta) / shape)
    else:
        result = 1.0 / (1.0 + (t / np.exp(eta)) ** shape)
    return np.asarray(np.where(days <= 0, 1.0, result), dtype=np.float64)


def first_day(cdf: FloatArray, level: float | None) -> float | None:
    """First answer day with F >= level; None when not reached by day 90 (B10)."""
    if level is None:
        return None
    reached = cdf >= level - 1e-12
    return float(ANSWER_DAYS[reached.argmax()]) if reached.any() else None


def reasons(model: LandmarkModel, x: FloatArray) -> list[Reason]:
    """The features that push this prediction most. A 0/1 level the item does not have is
    left out: "spend_area=Sales: 0" (not being Sales) read as a confusing reason."""
    coefficients = np.asarray(model.coefficients, dtype=np.float64)
    contribution = coefficients * (x - np.asarray(model.train_means, dtype=np.float64))
    # Cox: + = higher hazard = paid sooner; AFT: + = longer time = paid later
    toward_sooner = contribution if model.family == "cox" else -contribution
    shown = [i for i in range(len(x)) if not (model.columns[i].kind in LEVEL_KINDS and x[i] == 0.0)]
    order = sorted(shown, key=lambda i: -abs(float(toward_sooner[i])))[:N_REASONS]
    return [
        Reason(
            feature=model.columns[i].name,
            value=float(x[i]),
            effect="sooner" if toward_sooner[i] > 0 else "later",
        )
        for i in order
        if toward_sooner[i] != 0
    ]


def rule_hits(state: PoState, bundle: Bundle) -> list[str]:
    """Worklist rules (D1) from the facts about today the caller gave; strict '>' as in SQL."""
    hits: list[str] = []
    before_gr = state.item_category == BEFORE_GR
    waiting = state.days_ir_without_gr_today
    if before_gr and waiting is not None and waiting > RULE_DAYS:
        hits.append("a: invoice without goods receipt > 7 days (purchasing / warehouse)")
    blocked = state.days_gr_with_block_today
    if before_gr and blocked is not None and blocked > RULE_DAYS:
        hits.append("b: payment block not removed > 7 days after GR (accounts payable)")
    age = state.days_open_today
    if age is not None and age > bundle.p90_days[state.item_category]:
        hits.append("d: open past the category P90 (accounts payable)")
    return hits


def notes(state: PoState, bundle: Bundle) -> list[str]:
    found: list[str] = []
    if state.vendor not in bundle.vendors:
        found.append(
            f"vendor has no history before {bundle.trained_until}: the average vendor was used"
        )
    for source in LEVEL_SOURCES:
        value: str | None = getattr(state, source)
        if value is not None and value not in bundle.known_levels[source]:
            found.append(
                f"{source} {value!r} was not seen in training: it counts as the most common one"
            )
    return found


def history(state: PoState, model: LandmarkModel) -> History:
    curve = model.vendor_curves.get(state.vendor)
    source: Literal["vendor", "category"] = "vendor"
    if curve is None:
        curve, source = model.category_curves[state.item_category], "category"
    p30, p60, p90 = curve.p_paid
    return History(
        source=source,
        n_items=curve.n_items,
        p_paid_30=p30,
        p_paid_60=p60,
        p_paid_90=p90,
        median_days=curve.median_days,
    )


def history_notes(answer: History) -> list[str]:
    if answer.source == "vendor":
        return []
    return ["vendor has too few items at this landmark: history is its category's"]


def predict(state: PoState, bundle: Bundle) -> Prediction:
    model = bundle.models[state.landmark]
    x = encode_state(model, raw_features(state, bundle))
    eta = float(np.dot(np.asarray(model.coefficients), x)) + model.intercept
    category = state.item_category
    s = survival(model, eta, category, ANSWER_DAYS)
    cdf = 1.0 - s
    slow_day = bundle.p75_days[category]
    horizon = slow_day - state.days_create_to_landmark
    p_slow = float(survival(model, eta, category, np.array([horizon]))[0]) if horizon > 0 else 1.0
    p_paid = {h: float(cdf[h]) for h in HORIZONS}
    answer = history(state, model)
    return Prediction(
        landmark=state.landmark,
        history=answer,
        model=model.family,
        p_paid_30=p_paid[30],
        p_paid_60=p_paid[60],
        p_paid_90=p_paid[90],
        median_days=first_day(cdf, 0.5),
        interval_low_days=first_day(cdf, model.interval_lo),
        interval_high_days=first_day(cdf, model.interval_hi),
        p_slow=p_slow,
        slow_day=slow_day,
        alarm=None if model.alarm_threshold >= 1.0 else p_slow > model.alarm_threshold,
        reasons=reasons(model, x),
        rule_hits=rule_hits(state, bundle),
        notes=notes(state, bundle) + history_notes(answer),
    )
