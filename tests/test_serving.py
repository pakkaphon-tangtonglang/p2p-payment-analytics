"""serving.py: predictions from plain numbers, checked against hand-worked answers."""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from p2p.ml.serving import (
    AFTER_GR,
    BEFORE_GR,
    RAW_SOURCES,
    Bundle,
    LandmarkModel,
    PoState,
    predict,
    raw_features,
)
from tests.serving_fake import GR_PRIOR_DAYS, VENDOR_LAG_DAYS, fake_bundle, request

REAL_BUNDLE = Path("models/serving_bundle.json")


def state(**changes: object) -> PoState:
    return PoState.model_validate(request(**changes))


def test_cox_probabilities_follow_the_baseline_and_vendor_prior() -> None:
    result = predict(state(), fake_bundle())
    ratio = math.exp(-2.0 * 0.25)  # unknown vendor -> slow prior 0.25
    assert result.p_paid_30 == pytest.approx(1.0 - math.exp(-0.30 * ratio))
    assert result.p_paid_90 == pytest.approx(1.0 - math.exp(-0.90 * ratio))
    assert result.p_slow == pytest.approx(math.exp(-1.12 * ratio))  # P75 = 112 days
    assert result.median_days is None  # 114 days: after 90, not reported (B10)
    assert result.alarm is None  # L0 threshold 1.0: the alarm can never fire


def test_unknown_vendor_is_flagged() -> None:
    assert predict(state(), fake_bundle()).notes == [
        "vendor has no history before 2018-10-11: the average vendor was used",
        "vendor has too few items at this landmark: history is its category's",
    ]
    assert predict(state(vendor="V1"), fake_bundle()).notes == []


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"spend_area": "sales"}, ["spend_area 'sales'"]),  # typo of "Sales"
        ({"spend_area": "Sales "}, ["spend_area 'Sales '"]),
        (
            {"company": "companyID_9999", "document_type": "EC Purchase order"},
            ["document_type 'EC Purchase order'", "company 'companyID_9999'"],
        ),
        ({"spend_area": "Sales"}, []),
    ],
)
def test_levels_not_seen_in_training_are_flagged(
    changes: dict[str, object], expected: list[str]
) -> None:
    found = predict(state(vendor="V1", **changes), fake_bundle()).notes
    assert [note.split(" was not seen")[0] for note in found] == expected


def test_document_type_and_company_are_optional() -> None:
    body = request(vendor="V1")
    del body["document_type"], body["company"]
    assert predict(PoState.model_validate(body), fake_bundle()).notes == []


def test_history_is_the_vendor_curve_when_there_is_one() -> None:
    known = predict(state(vendor="V1"), fake_bundle()).history
    assert (known.source, known.n_items) == ("vendor", 40)
    assert [known.p_paid_30, known.p_paid_60, known.p_paid_90] == [0.05, 0.1, 0.3]
    assert known.median_days is None  # past day 90 (B10)
    other = predict(state(), fake_bundle()).history
    assert (other.source, other.p_paid_60, other.median_days) == ("category", 0.5, 60.0)
    # V1 has its own curve at L0 only: at L1 it gets the category's
    at_gr = state(vendor="V1", landmark="L1", days_create_to_landmark=5.0, days_create_to_gr=5.0)
    assert predict(at_gr, fake_bundle()).history.source == "category"


@pytest.mark.parametrize(
    "broken",
    [
        {"category_curves": {BEFORE_GR: {"p_paid": [0.1, 0.2, 0.3], "n_items": 5}}},
        {"vendor_curves": {"V": {"p_paid": [0.5, 0.4, 0.6], "n_items": 50}}},
        {"vendor_curves": {"V": {"p_paid": [0.1, 0.2], "n_items": 50}}},
        {"vendor_curves": {"V": {"p_paid": [0.1, 0.2, 1.2], "n_items": 50}}},
    ],
    ids=["one category missing", "falls with time", "two horizons", "above one"],
)
def test_bundle_with_a_broken_history_curve_is_refused(broken: dict[str, object]) -> None:
    l0 = fake_bundle().models["L0"].model_dump() | broken
    with pytest.raises(ValidationError):
        LandmarkModel.model_validate(l0)


def test_reason_sign_for_a_slow_vendor_under_cox() -> None:
    result = predict(state(vendor="V1"), fake_bundle())
    assert [(r.feature, r.effect) for r in result.reasons] == [("vendor_slow_rate", "later")]


def test_lognormal_median_and_open_interval() -> None:
    at_gr = state(
        landmark="L1", days_create_to_landmark=GR_PRIOR_DAYS, days_create_to_gr=GR_PRIOR_DAYS
    )
    result = predict(at_gr, fake_bundle())
    assert result.median_days == 40.0  # gr lag = the prior -> eta = log 40
    assert result.interval_low_days == 12.0  # 40 * exp(-1.2816) = 11.1 -> first whole day
    assert result.interval_high_days is None  # conformal level: open above
    later = predict(at_gr.model_copy(update={"item_category": AFTER_GR}), fake_bundle())
    assert later.median_days == 49.0  # 40 * exp(0.2) = 48.9


def test_aft_reason_sign_for_a_late_goods_receipt() -> None:
    late_gr = state(
        landmark="L1", vendor="V1", days_create_to_landmark=30.0, days_create_to_gr=30.0
    )
    result = predict(late_gr, fake_bundle())
    assert math.log1p(30.0) > math.log1p(VENDOR_LAG_DAYS)
    assert result.reasons[0].feature == "gr_lag_vs_vendor"
    assert result.reasons[0].effect == "later"


def test_weibull_weekday_dummy() -> None:
    thursday = predict(state(landmark="L2", ir_weekday=3), fake_bundle())
    monday = predict(state(landmark="L2", ir_weekday=0), fake_bundle())
    assert thursday.median_days == 34.0  # 30 e^0.3 sqrt(ln 2) = 33.7
    assert monday.median_days == 25.0  # 30 sqrt(ln 2) = 24.98


def test_a_level_the_item_does_not_have_is_not_a_reason() -> None:
    # "ir_weekday=3: 0" read as "not a Thursday" was a confusing reason (re-audit B13)
    monday = predict(state(landmark="L2", ir_weekday=0), fake_bundle())
    assert [r.feature for r in monday.reasons] == []
    thursday = predict(state(landmark="L2", ir_weekday=3), fake_bundle())
    assert [(r.feature, r.value) for r in thursday.reasons] == [("ir_weekday=3", 1.0)]


def test_past_the_slow_day_is_slow_for_sure() -> None:
    old = state(landmark="L1", days_create_to_landmark=120.0, days_create_to_gr=120.0)
    result = predict(old, fake_bundle())
    assert result.p_slow == 1.0
    assert result.alarm is True


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"days_ir_without_gr_today": 7.0}, []),  # strict '>' as in sql/06
        ({"days_ir_without_gr_today": 7.5}, ["a"]),
        ({"days_gr_with_block_today": 8.0}, ["b"]),
        ({"days_open_today": 135.0}, ["d"]),  # before-GR P90 = 134
        ({"days_open_today": 135.0, "item_category": AFTER_GR}, []),  # after-GR P90 = 180
    ],
)
def test_worklist_rules(changes: dict[str, object], expected: list[str]) -> None:
    hits = predict(state(**changes), fake_bundle()).rule_hits
    assert [hit[0] for hit in hits] == expected


@pytest.mark.parametrize(
    "changes",
    [
        {"landmark": "L1"},  # no days_create_to_gr
        {"landmark": "L2"},  # no ir_weekday
        {"days_create_to_landmark": 3.0},  # L0 is the Create
        {"item_category": "2-way match"},  # 3-way only (C2)
        {"value_eur": -1.0},
        {"value_eur": float("nan")},  # crashed the API with a 500
        {"value_eur": float("inf")},  # answered "paid in 1 day"
        {"days_open_today": float("nan")},
        {"days_create_to_gr": 3.0},  # L0: no goods receipt yet at the Create
        # L1 is the first GR, so the GR day is the landmark day
        {"landmark": "L1", "days_create_to_landmark": 5.0, "days_create_to_gr": 40.0},
        # L2 is the first IR: a GR after it had not happened by the landmark
        {
            "landmark": "L2",
            "ir_weekday": 2,
            "days_create_to_landmark": 20.0,
            "days_create_to_gr": 50.0,
        },
        {"days_create_to_gr_typo": 3.0},  # a misspelt field must not be dropped silently
        {"vendor": "v" * 1000},
        {"ir_weekday": 3},  # L0: no invoice yet
        # L1: the weekday is an L2 input, it would be ignored silently
        {
            "landmark": "L1",
            "days_create_to_landmark": 5.0,
            "days_create_to_gr": 5.0,
            "ir_weekday": 3,
        },
        # rules a and b are for invoice-before-GR items only
        {"item_category": AFTER_GR, "days_gr_with_block_today": 9.0},
        # the GR is there, so "invoice without GR" (rule a) cannot be true today
        {
            "landmark": "L1",
            "days_create_to_landmark": 5.0,
            "days_create_to_gr": 5.0,
            "days_ir_without_gr_today": 30.0,
        },
        # today cannot be before the landmark
        {
            "landmark": "L1",
            "days_create_to_landmark": 50.0,
            "days_create_to_gr": 50.0,
            "days_open_today": 10.0,
        },
        {"value_eur": 1e308},  # answered "paid in 1 day"
        {"quantity_changes": 10**18},  # answered p_slow = 1 with an alarm
        {"po_items": 10**9},
        {"days_open_today": 1e9},
        # an invoice or a goods receipt cannot have waited longer than the item has existed
        {"days_open_today": 10.0, "days_ir_without_gr_today": 50.0},
        {"days_open_today": 10.0, "days_gr_with_block_today": 50.0},
        # no silent coercion of text: "yes" -> True, "3" -> 3
        {"has_requisition": "yes"},
        {"po_items": "3"},
        {"vendor": ""},
    ],
)
def test_invalid_requests_are_refused(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        state(**changes)


def test_bundle_with_a_missing_coefficient_is_refused() -> None:
    l0 = fake_bundle().models["L0"].model_dump()
    l0["coefficients"] = l0["coefficients"][:1]
    with pytest.raises(ValidationError):
        LandmarkModel.model_validate(l0)


def test_saved_bundle_answers_every_landmark() -> None:
    bundle = Bundle.model_validate_json(REAL_BUNDLE.read_text(encoding="utf-8"))
    assert set(bundle.models) == {"L0", "L1", "L2"}
    vendor = next(iter(bundle.vendors))
    for landmark, extra in [
        ("L0", {}),
        ("L1", {"days_create_to_landmark": 10.0, "days_create_to_gr": 10.0}),
        ("L2", {"days_create_to_landmark": 20.0, "days_create_to_gr": 10.0, "ir_weekday": 2}),
    ]:
        result = predict(state(landmark=landmark, vendor=vendor, **extra), bundle)
        probabilities = [result.p_paid_30, result.p_paid_60, result.p_paid_90]
        assert all(0.0 <= p <= 1.0 for p in [*probabilities, result.p_slow])
        assert probabilities == sorted(probabilities)
        assert result.median_days is None or 0.0 <= result.median_days <= 90.0
        history = [result.history.p_paid_30, result.history.p_paid_60, result.history.p_paid_90]
        assert history == sorted(history)
        assert result.history.source == "vendor" or result.history.n_items >= 30
    assert bundle.p75_days[BEFORE_GR] < bundle.p90_days[BEFORE_GR]


def _bundle_dict() -> dict[str, Any]:
    return fake_bundle().model_dump()


def test_raw_sources_lists_every_raw_feature() -> None:
    assert tuple(raw_features(PoState.model_validate(request()), fake_bundle())) == RAW_SOURCES


@pytest.mark.parametrize(
    "broken",
    [
        lambda b: b["models"].pop("L2"),
        lambda b: b["models"].__setitem__("L1", b["models"]["L2"]),
        lambda b: b["p90_days"].pop(AFTER_GR),
        lambda b: b["known_levels"].pop("spend_area"),
        lambda b: b["models"]["L0"]["columns"][0].__setitem__("source", "vendor_typo"),
    ],
    ids=["no L2", "L2 model under L1", "no P90", "no spend levels", "unknown source"],
)
def test_incomplete_bundle_fails_at_load(broken: Callable[[dict[str, Any]], object]) -> None:
    bundle = _bundle_dict()
    broken(bundle)
    with pytest.raises(ValidationError):
        Bundle.model_validate(bundle)
