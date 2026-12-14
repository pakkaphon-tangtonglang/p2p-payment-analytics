"""Signal check (decision log C1): metric code matches the reference libraries, no data from
after T or from the future of an item reaches a feature, and the split keeps POs whole."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sksurv.metrics import concordance_index_ipcw
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
from SurvivalEVAL.Evaluations.MeanError import mean_error

from p2p.ml import signal_check as sc
from p2p.ml.concordance import UnoConcordance
from p2p.ml.survival_adapters import StepCurve, mae_po_surrogates
from p2p.transform.cases import SPLIT_CUTOFF

FIXTURES = Path(__file__).parent / "fixtures"


def _golden_events() -> pd.DataFrame:
    events = pd.read_csv(FIXTURES / "golden_events.csv", dtype=str)
    events["event_seq"] = events["event_seq"].astype(int)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    return events


def _survival_sample(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time = np.round(rng.exponential(30, n), 0)  # whole days: many tied times
    event = rng.random(n) < 0.6
    estimate = np.round(rng.normal(size=n), 1)  # tied estimates too
    return time, event, estimate


# --- metrics match the libraries ---------------------------------------------------------


@pytest.mark.parametrize("n", [40, 900, 3000])
def test_fast_uno_c_equals_scikit_survival(n: int) -> None:
    rng = np.random.default_rng(n)
    train_t, train_e, _ = _survival_sample(rng, 2000)
    time, event, estimate = _survival_sample(rng, n)
    train, test = Surv.from_arrays(train_e, train_t), Surv.from_arrays(event, time)
    tau = 40.0
    expected = concordance_index_ipcw(train, test, estimate, tau=tau)[0]
    early = time < tau
    ipcw = np.zeros(n)
    ipcw[early] = CensoringDistributionEstimator().fit(train).predict_ipcw(test[early])
    assert UnoConcordance(time, event, estimate, ipcw, tau).score() == pytest.approx(expected)


def test_fast_uno_c_counts_equal_repeating_rows() -> None:
    # a bootstrap draw = some items 0, 1, 2, ... times: must equal scoring the repeated rows
    rng = np.random.default_rng(7)
    train_t, train_e, _ = _survival_sample(rng, 2000)
    time, event, estimate = _survival_sample(rng, 700)
    counts = rng.poisson(1.0, 700).astype(np.int64)
    rows = np.repeat(np.arange(700), counts)
    train, test = Surv.from_arrays(train_e, train_t), Surv.from_arrays(event, time)
    expected = concordance_index_ipcw(train, test[rows], estimate[rows], tau=40.0)[0]
    early = time < 40.0
    ipcw = np.zeros(700)
    ipcw[early] = CensoringDistributionEstimator().fit(train).predict_ipcw(test[early])
    scorer = UnoConcordance(time, event, estimate, ipcw, 40.0)
    assert scorer.score(counts) == pytest.approx(expected)


@pytest.mark.parametrize("horizon", [None, 45.0])
def test_mae_po_surrogates_reproduce_survival_eval(horizon: float | None) -> None:
    rng = np.random.default_rng(3)
    train_t = np.round(rng.exponential(30, 800), 1)
    train_e = rng.random(800) < 0.6
    time = np.round(rng.exponential(30, 300), 1)
    event = rng.random(300) < 0.5
    time[:2], event[:2] = [500.0, 900.0], False  # censored after the last train time
    predicted = rng.exponential(30, 300)
    expected = mean_error(
        predicted, time, event, train_t, train_e, method="Pseudo_obs", truncated_time=horizon
    )
    surrogate, weight = mae_po_surrogates(time, event, train_t, train_e)
    cap = np.inf if horizon is None else horizon
    error = np.abs(np.minimum(surrogate, cap) - np.minimum(predicted, cap))
    assert np.average(error, weights=weight) == pytest.approx(expected)


# --- point predictions -------------------------------------------------------------------


def test_step_median_first_time_at_or_below_half() -> None:
    times = np.array([1.0, 2.0, 3.0])
    assert sc.step_median(times, np.array([0.8, 0.5, 0.2])) == 2.0


def test_step_median_extends_line_from_start_when_curve_stops_above_half() -> None:
    # S stops at 0.75 on day 10: the line from (0, 1) reaches 0.5 on day 20
    assert sc.step_median(np.array([5.0, 10.0]), np.array([0.9, 0.75])) == pytest.approx(20.0)


def test_cox_median_matches_the_survival_curve() -> None:
    baseline = StepCurve(np.array([1.0, 2.0, 3.0]), np.array([0.2, 0.5, 1.0]), 0.0)
    # hazard ratio 1: S = exp(-H) <= 0.5 when H >= ln 2 = 0.69 -> day 3
    # hazard ratio 2: 2H >= 0.69 -> H >= 0.35 -> day 2
    medians = sc.cox_medians(baseline, np.log(np.array([1.0, 2.0])))
    assert medians.tolist() == [3.0, 2.0]


# --- time-aware vendor encoding ----------------------------------------------------------


def test_vendor_rate_uses_only_labels_known_strictly_before_the_create() -> None:
    ts = pd.Timestamp("2018-03-01T00:00:00Z")
    labels = pd.DataFrame(
        {
            "vendor": ["V", "V", "V", "W"],
            "known_ts": [ts - pd.Timedelta(days=5), ts, ts + pd.Timedelta(days=1), ts],
            "label": [1.0, 1.0, 1.0, 1.0],
        }
    )
    queries = pd.DataFrame(
        {"vendor": ["V", "V", "X"], "create_ts": [ts, ts - pd.Timedelta(days=9), ts]}
    )
    rate = sc.vendor_slow_rate(queries, labels, smoothing=2.0, prior=0.25)
    # V at ts: only the label known 5 days before (same-moment and later ones are unknown)
    assert rate.tolist() == pytest.approx([(1 + 2 * 0.25) / 3, 0.25, 0.25])


# --- split, landmarks, data before T -------------------------------------------------------


def test_every_fold_follow_up_covers_tau() -> None:
    sc.check_follow_up()
    for cutoff in sc.FOLD_CUTOFFS.values():
        assert (SPLIT_CUTOFF - cutoff) / pd.Timedelta(days=1) >= sc.TAU_DAYS
        assert (cutoff - sc.LOG_START) / pd.Timedelta(days=1) >= sc.TAU_DAYS


def test_signal_check_input_ends_before_t() -> None:
    events = _golden_events()
    kept = sc.events_before_split(events)
    assert kept["timestamp"].max() < SPLIT_CUTOFF
    assert len(kept) == int((events["timestamp"] < SPLIT_CUTOFF).sum())


def test_outcomes_as_of_t_ignore_events_after_t() -> None:
    events = _golden_events()
    full = sc.outcomes_as_of(events, SPLIT_CUTOFF)
    cut = sc.outcomes_as_of(sc.events_before_split(events), SPLIT_CUTOFF)
    pd.testing.assert_frame_equal(full, cut)


def test_deleted_items_stay_unpaid_at_risk_until_the_cutoff() -> None:
    # B3 rev. 1.2 (Fine-Gray): time = view cutoff - Create, not the delete day
    outcomes = sc.outcomes_as_of(_golden_events(), SPLIT_CUTOFF)
    unpaid = outcomes.loc[outcomes["event_observed"] == 0]
    assert (unpaid["time"] == unpaid["log_end_days"]).all()
    paid = outcomes.loc[outcomes["event_observed"] == 1]
    assert (paid["time"] == paid["duration_days"]).all()


def test_split_keeps_a_po_in_one_set_and_only_three_way() -> None:
    cutoff = sc.FOLD_CUTOFFS[3]
    outcomes = sc.outcomes_as_of(_golden_events(), SPLIT_CUTOFF)
    train, valid = sc.split_fold(sc.outcomes_as_of(_golden_events(), cutoff), outcomes, cutoff)
    assert set(train["purchasing_document"]).isdisjoint(valid["purchasing_document"])
    assert (train["create_ts"] < cutoff).all()
    assert (valid["po_first_create_ts"] >= cutoff).all()
    for frame in (train, valid):
        assert frame["item_category"].isin(sc.THREE_WAY).all()


def test_landmark_time_starts_at_the_landmark() -> None:
    frame = pd.DataFrame(
        {
            "time": [50.0, 50.0],
            "in_L1": [True, False],
            "in_L2": [True, True],
            "l1_days": [10.0, np.nan],
            "l2_days": [20.0, 5.0],
        }
    )
    assert sc.landmark_rows(frame, "L0")["t"].tolist() == [50.0, 50.0]
    assert sc.landmark_rows(frame, "L1")["t"].tolist() == [40.0]
    assert sc.landmark_rows(frame, "L2")["t"].tolist() == [30.0, 45.0]


def test_shuffle_keeps_each_category_outcomes() -> None:
    train = pd.DataFrame(
        {
            "item_category": ["a"] * 4 + ["b"] * 3,
            "t": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0],
            "event": [True, False, True, False, True, True, False],
        }
    )
    shuffled = sc.shuffle_outcomes(train, np.random.default_rng(0))
    for _, group in shuffled.groupby("item_category"):
        original = train.loc[group.index]
        assert sorted(zip(group["t"], group["event"], strict=True)) == sorted(
            zip(original["t"], original["event"], strict=True)
        )


def test_bootstrap_moves_items_of_a_po_together() -> None:
    po = pd.Series(["A", "A", "B", "C", "C", "C"])
    for counts in sc.po_bootstrap_counts(po, 20, np.random.default_rng(1)):
        assert counts[0] == counts[1]
        assert counts[3] == counts[4] == counts[5]
        assert counts[[0, 2, 3]].sum() == 3  # 3 POs drawn


# --- slow labels feeding the vendor rate (review 2026-12-09) -----------------------------

GOLDEN_THRESHOLDS = pd.DataFrame(
    {
        "item_category": ["3-way match, invoice before GR", "3-way match, invoice after GR"],
        "p75_days": [30.0, 40.0],
        "p90_days": [60.0, 80.0],
    }
)


def test_every_slow_label_is_known_at_create_plus_p75() -> None:
    # fast (0) and slow (1) labels share one known moment, so the rate cannot count a
    # vendor's fast items before its slow ones (that would be vendor activity, C3)
    events = sc.events_before_split(_golden_events())
    labels = sc.slow_labels(events, GOLDEN_THRESHOLDS)
    assert set(labels["label"]) <= {0.0, 1.0}
    assert labels["label"].nunique() == 2  # the fixture has both fast and slow items
    cases = sc.outcomes_as_of(events, SPLIT_CUTOFF).set_index("case_id")
    p75 = GOLDEN_THRESHOLDS.set_index("item_category")["p75_days"]
    known = cases.loc[labels["case_id"], "create_ts"] + pd.to_timedelta(
        cases.loc[labels["case_id"], "item_category"].map(p75), unit="D"
    )
    assert (labels["known_ts"].to_numpy() == known.to_numpy()).all()
    assert (labels["known_ts"] < SPLIT_CUTOFF).all()


def test_labels_known_before_a_cutoff_do_not_depend_on_later_events() -> None:
    events = sc.events_before_split(_golden_events())
    cutoff = pd.Timestamp("2018-07-27T00:00:00Z")
    early = sc.slow_labels(events.loc[events["timestamp"] < cutoff], GOLDEN_THRESHOLDS, cutoff)
    late = sc.slow_labels(events, GOLDEN_THRESHOLDS)
    late = late.loc[late["known_ts"] < cutoff].reset_index(drop=True)
    assert len(early) > 0
    pd.testing.assert_frame_equal(early, late)


# --- Cox end to end on synthetic data ----------------------------------------------------


def _synthetic_landmark_set(rng: np.random.Generator, n: int) -> pd.DataFrame:
    x = rng.normal(size=n)
    category = np.where(rng.random(n) < 0.7, sc.THREE_WAY[0], sc.THREE_WAY[1])
    limit = np.where(category == sc.THREE_WAY[1], 70.0, 150.0)  # after-GR followed up less
    paid_at = rng.exponential(40 * np.exp(-0.8 * x))
    return pd.DataFrame(
        {
            "item_category": category,
            "x": x,
            "t": np.minimum(paid_at, limit),
            "event": paid_at <= limit,
        }
    )


def test_cox_predicts_every_row_and_ranks_by_the_signal() -> None:
    rng = np.random.default_rng(11)
    train, valid = _synthetic_landmark_set(rng, 3000), _synthetic_landmark_set(rng, 1000)
    cox, coefficients = sc.cox_predictions(train, valid, ["x"])
    assert np.isfinite(cox.risk).all() and np.isfinite(cox.median).all()
    assert coefficients["x"] > 0.5  # higher x = paid sooner
    assert np.corrcoef(valid["x"], cox.risk)[0, 1] > 0.9


def test_cox_baseline_of_each_category_ends_at_its_own_follow_up() -> None:
    from p2p.ml.survival_adapters import cox_stratified

    train = _synthetic_landmark_set(np.random.default_rng(12), 3000)
    fit = cox_stratified(train, train, ["x"], "t", "event", "item_category", 0.01)
    for category, rows in train.groupby("item_category"):
        assert fit.baseline_cumhaz[str(category)].times[-1] == pytest.approx(rows["t"].max())


def test_follow_up_shorter_than_tau_stops_the_check() -> None:
    frame = pd.DataFrame({"item_category": ["a", "a"], "t": [10.0, 30.0]})
    long = pd.DataFrame({"item_category": ["a"], "t": [90.0]})
    with pytest.raises(ValueError, match="shorter than tau"):
        sc.check_landmark_follow_up(long, frame, "L2")


# --- pass rule and verdict ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((0.05, 0.01, 0.20, 0.05, True, False), True),
        ((0.05, -0.01, 0.20, 0.05, True, False), False),  # C gain CI touches 0
        ((0.05, 0.01, 0.20, -0.02, True, False), False),  # MAE gain CI touches 0
        ((0.02, 0.01, 0.20, 0.05, True, False), False),  # C gain below 0.03
        ((0.05, 0.01, 0.09, 0.05, True, False), False),  # MAE gain below 10%
        ((0.05, 0.01, 0.20, 0.05, False, False), False),  # permuted refit kept the gain
        ((0.05, 0.01, 0.20, 0.05, True, True), False),  # leakage alarm
    ],
)
def test_pass_rule(args: tuple[float, float, float, float, bool, bool], expected: bool) -> None:
    assert sc.passes_rule(*args) is expected


def test_leak_alarm_thresholds() -> None:
    assert sc.leak_alarm(0.91, 0.0)
    assert sc.leak_alarm(0.6, 0.61)
    assert not sc.leak_alarm(0.90, 0.60)


def test_verdict_needs_every_deciding_fold_and_stops_on_a_leak() -> None:
    rows = pd.DataFrame(
        {
            "fold": [1, 2, 3, 1, 2, 3, 2],
            "landmark": ["L0"] * 3 + ["L1"] * 3 + ["L2"],
            "passes": [False, True, True, True, True, False, True],
            "leak_alarm": [False] * 6 + [True],
        }
    )
    assert sc.verdict(rows) == {"L0": "pass", "L1": "fail", "L2": "stop"}


def test_permutation_p_value_counts_the_observed_run_once() -> None:
    null = np.array([0.01, -0.02, 0.05, 0.10])
    assert sc.permutation_p_value(0.20, null) == pytest.approx(1 / 5)
    assert sc.permutation_p_value(0.05, null) == pytest.approx(3 / 5)
    assert sc.N_PERMUTATIONS >= 1 / sc.PERMUTATION_ALPHA - 1  # p can reach alpha at all


def test_deciding_mae_clips_predictions_and_surrogates_at_day_90() -> None:
    """B10: no model time past day 90 enters the deciding MAE-PO."""
    n = 4
    ref = sc.Reference(
        t=np.array([10.0, 50.0, 80.0, 30.0]),
        event=np.array([True, True, False, False]),
        ipcw=np.ones(n),  # Uno's C needs an event before tau
        surrogate=np.array([10.0, 50.0, 400.0, 95.0]),
        weight=np.ones(n),
    )
    km = sc.Predictions(risk=np.zeros(n), median=np.array([20.0, 20.0, 1000.0, 20.0]))
    cox = sc.Predictions(risk=np.zeros(n), median=np.array([10.0, 50.0, 90.0, 300.0]))
    scorer = sc.make_scorer(ref, km, cox)
    assert scorer.err_km.tolist() == [10.0, 30.0, 0.0, 70.0]
    assert scorer.err_cox.tolist() == [0.0, 0.0, 0.0, 0.0]
    unclipped = sc.make_scorer(ref, km, cox, horizon=None)
    assert unclipped.err_cox.tolist() == [0.0, 0.0, 310.0, 205.0]
