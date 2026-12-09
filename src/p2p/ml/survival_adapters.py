"""The only module that touches the survival libraries (import contract in pyproject.toml).

Each function takes and returns plain typed values, so the rest of the code never sees the
libraries' untyped objects.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
from SurvivalEVAL.Evaluations.util import KaplanMeierArea, km_mean

KM_TOLERANCE = 1e-9  # float slack when reading a quantile off S(t)


@dataclass(frozen=True)
class KmQuantile:
    """Kaplan-Meier time by which `share` of the group had the event.

    days = None when the curve never gets that low (not reached, "NR").
    lowest_survival = where the curve stops, reported next to an NR (D-B4 rev. 1.3).
    """

    share: float
    days: float | None
    lowest_survival: float


def km_quantiles(
    durations: npt.NDArray[np.float64],
    observed: npt.NDArray[np.bool_],
    shares: list[float],
) -> list[KmQuantile]:
    """Fit Kaplan-Meier once and read the first time S(t) <= 1 - share for each share.

    S(t) is a product of floats, so an exact 1 - share can land a hair above it (7/8 * 6/7 *
    ... = 0.25000000000000006): compare with KM_TOLERANCE, as sql/08_throughput.sql does.
    """
    if len(durations) == 0 or len(durations) != len(observed):
        msg = f"need matching non-empty arrays, got {len(durations)} and {len(observed)}"
        raise ValueError(msg)
    fitter = KaplanMeierFitter()
    fitter.fit(durations, event_observed=observed)  # pyright: ignore[reportUnknownMemberType]
    curve = pd.Series(
        fitter.survival_function_.iloc[:, 0].to_numpy(dtype=float),  # pyright: ignore[reportUnknownMemberType]
        index=fitter.survival_function_.index.to_numpy(dtype=float),  # pyright: ignore[reportUnknownMemberType]
    )
    lowest = float(curve.min())
    results: list[KmQuantile] = []
    for share in shares:
        reached = curve.index[curve.to_numpy() <= 1.0 - share + KM_TOLERANCE]
        results.append(KmQuantile(share, float(reached[0]) if len(reached) else None, lowest))
    return results


@dataclass(frozen=True)
class StepCurve:
    """A right-continuous step function: `heights[k]` holds from `times[k]` until the next time.

    Before `times[0]` the value is `start` (survival 1, cumulative hazard 0).
    """

    times: npt.NDArray[np.float64]
    heights: npt.NDArray[np.float64]
    start: float

    def at(self, t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        index = np.searchsorted(self.times, t, side="right") - 1
        return np.where(index >= 0, self.heights[np.maximum(index, 0)], self.start)


def km_curve(durations: npt.NDArray[np.float64], observed: npt.NDArray[np.bool_]) -> StepCurve:
    """Kaplan-Meier survival S(t) as a step curve."""
    fitter = KaplanMeierFitter()
    fitter.fit(durations, event_observed=observed)
    table = fitter.survival_function_
    times = table.index.to_numpy(dtype=np.float64)
    values = table.iloc[:, 0].to_numpy(dtype=np.float64)
    return StepCurve(times, values, 1.0)


@dataclass(frozen=True)
class CoxFit:
    """Stratified Cox: S(t | x, stratum) = exp(-baseline[stratum](t) * exp(log_partial_hazard))."""

    coefficients: pd.Series
    baseline_cumhaz: dict[str, StepCurve]
    log_partial_hazard: npt.NDArray[np.float64]  # one per row of the `predict_for` frame


def cox_stratified(
    train: pd.DataFrame,
    predict_for: pd.DataFrame,
    features: list[str],
    duration_col: str,
    event_col: str,
    strata_col: str,
    penalizer: float,
) -> CoxFit:
    """Fit lifelines CoxPHFitter with one baseline per stratum (Efron ties, L2 `penalizer`)."""
    fitter = CoxPHFitter(penalizer=penalizer)
    fitter.fit(
        train[[*features, duration_col, event_col, strata_col]],
        duration_col=duration_col,
        event_col=event_col,
        strata=[strata_col],
    )
    baseline = fitter.baseline_cumulative_hazard_
    times = baseline.index.to_numpy(dtype=np.float64)
    # lifelines puts every stratum on the union of all strata's times; keep each stratum's
    # curve only up to its own last train time, so it ends where that stratum's data ends
    last_time = train.groupby(strata_col)[duration_col].max()
    curves: dict[str, StepCurve] = {}
    for stratum in baseline.columns:
        own = times <= float(last_time[stratum])
        heights = baseline[stratum].to_numpy(dtype=np.float64)[own]
        curves[str(stratum)] = StepCurve(times[own], heights, 0.0)
    log_hazard = fitter.predict_log_partial_hazard(predict_for[features])
    params = fitter.params_
    names = [str(name) for name in params.index]
    coefficients = pd.Series(params.to_numpy(dtype=np.float64), index=names)
    return CoxFit(
        coefficients=coefficients,
        baseline_cumhaz=curves,
        log_partial_hazard=np.asarray(log_hazard, dtype=np.float64),
    )


def inverse_censoring_weights(
    train_time: npt.NDArray[np.float64],
    train_event: npt.NDArray[np.bool_],
    test_time: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """1 / G(t) with G = Kaplan-Meier of the censoring times on train (scikit-survival)."""
    estimator = CensoringDistributionEstimator()
    estimator.fit(Surv.from_arrays(train_event, train_time))
    test = Surv.from_arrays(np.ones(len(test_time), dtype=bool), test_time)
    return np.asarray(estimator.predict_ipcw(test), dtype=np.float64)


def mae_po_surrogates(
    time: npt.NDArray[np.float64],
    event: npt.NDArray[np.bool_],
    train_time: npt.NDArray[np.float64],
    train_event: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Per-item (surrogate time, weight) of MAE-PO (Qi et al. 2023), so it can be bootstrapped.

    Same steps as SurvivalEVAL `mean_error(method="Pseudo_obs", weighted=True)`: an event keeps
    its time; a censored item's surrogate is its pseudo-observation on the train Kaplan-Meier
    curve, weighted by 1 - S_train(censor time). Then
    MAE-PO = weighted mean of |surrogate - predicted|, equal to SurvivalEVAL's number, and
    `truncated_time` there = clip both at the same horizon. The surrogates do not depend on the
    model. A surrogate depends only on where the censor time falls among the train times, so
    it is computed once per position instead of once per item.
    """
    km = KaplanMeierArea(train_time, train_event)
    events = np.asarray(km.events, dtype=np.float64)
    population = np.asarray(km.population_count, dtype=np.float64)
    times = np.asarray(km.survival_times, dtype=np.float64)
    probs = np.asarray(km.survival_probabilities, dtype=np.float64)
    keep = np.flatnonzero(events != 0)
    if keep[-1] != len(events) - 1:
        keep = np.append(keep, len(events) - 1)
    times, population, events, probs = times[keep], population[keep], events[keep], probs[keep]
    n_train = len(train_time)
    sub_expect = float(km_mean(times.copy(), probs.copy()))
    multiplier = 1 - events / population
    multiplier_total = 1 - events / (population + 1)

    surrogate = time.astype(np.float64).copy()
    censored = np.flatnonzero(~event)
    insert_at = np.searchsorted(times, time[censored], side="right")
    cache: dict[int, float] = {}
    for item, position in zip(censored.tolist(), insert_at.tolist(), strict=True):
        if position in cache:
            surrogate[item] = cache[position]
            continue
        if position == len(times):  # after the last train time: depends on the time itself
            curve = np.cumprod(multiplier_total)
            expect = float(km_mean(np.append(times, time[item]), np.append(curve, curve[-1])))
        else:
            total = multiplier.copy()
            total[:position] = multiplier_total[:position]
            expect = float(km_mean(times, np.cumprod(total)))
            cache[position] = (n_train + 1) * expect - n_train * sub_expect
        surrogate[item] = (n_train + 1) * expect - n_train * sub_expect

    weights = np.ones(len(time))
    weights[~event] = 1 - np.asarray(km.predict(time[~event]), dtype=np.float64)
    return surrogate, weights
