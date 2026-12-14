"""Cost-based alarms (PLAN "Worklist / alarms", decision log B4, D4-D7).

Question: at a landmark, is it worth checking an item now so that it does not end up "slower
than typical" (unpaid and not deleted on its P75 day, B4)?

- P(slow | landmark) = S_L(P75 - days from Create to the landmark | x), from the model the
  selection picked for that landmark (C6), fit on the fold's train.
- Cost in staff minutes (D4), Fahrenkrog-Petersen et al. 2022 (D7): an intervention costs
  `alarm` minutes, prevents a slow outcome with probability `effectiveness`, and a false alarm
  costs `compensation` extra. A slow item nobody chased costs `slow` minutes (D6).
- Policies on the same items: none / rules only (rule a or b fired before the P75 day) /
  model only / model + rules (one intervention per item).
- The model threshold is tuned on fold 2 (items whose P75 day falls before T); the result is
  reported on fold 3 (B4 rev. 1.1: report only, never used to choose).
- Who can be alarmed at a landmark: open at the landmark, the landmark before the P75 day,
  and a slow label (deleted before the P75 day = no label, B4).
"""

from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ml import features as ft
from p2p.ml.landmark_models import (
    AFT_PENALIZER,
    HORIZONS,
    LandmarkData,
    build_landmark_data,
    vendor_labels,
    with_category_flag,
)
from p2p.ml.signal_check import (
    COX_PENALIZER,
    FOLD_CUTOFFS,
    THREE_WAY,
    events_before_split,
    outcomes_as_of,
    outcomes_full_log,
    slow_labels,
    split_fold,
)
from p2p.ml.survival_adapters import aft_best, cox_stratified, km_curve, xgbse_debiased_bce
from p2p.ml.thresholds import learn_thresholds
from p2p.transform.cases import SPLIT_CUTOFF

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

TUNE_FOLD = 2
REPORT_FOLD = 3
RULES_THAT_PREVENT = ("rule_a", "rule_b")  # rule d fires after P90 > P75: too late
THRESHOLD_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
EUR_PER_MINUTE = 0.45  # D4 base (range 0.30-0.75)
THB_PER_MINUTE = 3.0  # D4 Thai column (range 2-4)
RATIOS = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0)  # D6 / D7 slow cost / alarm cost
EFFECTIVENESS = (0.25, 0.5, 0.75)  # D7
ALARM_MINUTES = (5.0, 10.0, 20.0)  # D5
CHECK_RATIOS = (2.0, 3.0, 4.0, 5.0, 6.0)  # D7: the sign must hold in ratio 2-6 x eff 0.25-0.75
BREAKEVEN_RATIOS = np.round(np.arange(0.5, 20.01, 0.25), 2)


@dataclass(frozen=True)
class CostParams:
    """D5-D7 base case, in staff minutes."""

    alarm: float = 10.0
    slow: float = 30.0
    effectiveness: float = 0.5
    compensation: float = 0.0


def policy_cost(slow: BoolArray, intervene: BoolArray, params: CostParams) -> float:
    """Expected minutes: each intervention costs `alarm` (+ `compensation` if the item was not
    going to be slow) and leaves (1 - effectiveness) of a slow outcome; no intervention leaves
    the whole slow cost."""
    chased = params.alarm + np.where(
        slow, (1.0 - params.effectiveness) * params.slow, params.compensation
    )
    left = np.where(slow, params.slow, 0.0)
    return float(np.where(intervene, chased, left).sum())


def analytic_threshold(params: CostParams) -> float:
    """Alarm when q (alarm + comp... ) pays: q (e S + c) > a + c, so q* = (a + c) / (e S + c)."""
    return (params.alarm + params.compensation) / (
        params.effectiveness * params.slow + params.compensation
    )


def tune_threshold(
    p_slow: FloatArray, slow: BoolArray, rule_hit: BoolArray, params: CostParams
) -> float:
    """The grid threshold with the lowest cost of "model + rules"; ties -> the higher one
    (fewer alarms for the same cost)."""
    costs = np.array(
        [policy_cost(slow, (p_slow > theta) | rule_hit, params) for theta in THRESHOLD_GRID]
    )
    best = np.flatnonzero(costs == costs.min())
    return float(THRESHOLD_GRID[best[-1]])


# --- P(slow) at a landmark ---------------------------------------------------------------------


def slow_probability(model: str, data: LandmarkData, horizon: FloatArray) -> FloatArray:
    """S_L(horizon_i | x_i) = P(still unpaid `horizon_i` days after the landmark) for every
    evaluation row, from `model` fit on data.train."""
    train, evaluate = data.train, data.evaluate
    survival = np.full(len(evaluate), np.nan)
    if model == "km":
        for category, rows in train.groupby("item_category"):
            curve = km_curve(rows["t"].to_numpy(dtype=float), rows["event"].to_numpy(dtype=bool))
            target = (evaluate["item_category"] == category).to_numpy()
            survival[target] = curve.at(horizon[target])
    elif model == "cox":
        features = data.encoder.names
        fit = cox_stratified(
            train, evaluate, features, "t", "event", "item_category", COX_PENALIZER
        )
        for category, baseline in fit.baseline_cumhaz.items():
            target = (evaluate["item_category"] == category).to_numpy()
            ratio = np.exp(fit.log_partial_hazard[target])
            survival[target] = np.exp(-baseline.at(horizon[target]) * ratio)
    elif model == "aft":
        columns = [*data.encoder.names, "is_after_gr"]
        train, evaluate = with_category_flag(train), with_category_flag(evaluate)
        fit = aft_best(train, evaluate, columns, "t", "event", HORIZONS, AFT_PENALIZER, horizon)
        survival = fit.survival_at
    elif model == "xgbse":
        columns = [*data.encoder.names, "is_after_gr"]
        train, evaluate = with_category_flag(train), with_category_flag(evaluate)
        survival = xgbse_debiased_bce(train, evaluate, columns, "t", "event").at(horizon)
    else:
        msg = f"unknown model {model!r}"
        raise ValueError(msg)
    if np.isnan(survival).any():
        msg = f"{model}: no P(slow) for some rows"
        raise ValueError(msg)
    return survival


# --- the alarm sets ----------------------------------------------------------------------------


@dataclass(frozen=True)
class AlarmSet:
    """Rows that can be alarmed at one landmark of one fold."""

    fold: int
    landmark: str
    case_id: pd.Series
    p_slow: dict[str, FloatArray]  # model -> P(slow)
    slow: BoolArray
    rule_hit: BoolArray  # rule a or b fired before the item's P75 day
    landmark_ts: pd.Series  # when the model alarm would go out
    vendor: pd.Series
    value_eur: FloatArray  # net worth of the item at its first Create


def eligible_rows(
    data: LandmarkData, outcomes: pd.DataFrame, labels: pd.DataFrame, thresholds: pd.DataFrame
) -> pd.DataFrame:
    """case_id, horizon (days from landmark to P75 day), slow, deadline_ts, landmark_ts for the
    evaluation rows that have a slow label and reach the landmark before their P75 day."""
    landmark_days = {"L0": None, "L1": "l1_days", "L2": "l2_days"}[data.landmark]
    info = outcomes[["case_id", "create_ts", "item_category", "l1_days", "l2_days"]]
    rows = data.evaluate[["case_id"]].merge(info, on="case_id", how="left", validate="one_to_one")
    rows = rows.merge(thresholds[["item_category", "p75_days"]], on="item_category", how="left")
    rows = rows.merge(labels[["case_id", "label"]], on="case_id", how="left", validate="one_to_one")
    days = 0.0 if landmark_days is None else rows[landmark_days].astype(float)
    rows["landmark_days"] = days
    rows["horizon"] = rows["p75_days"] - rows["landmark_days"]
    rows["deadline_ts"] = rows["create_ts"] + pd.to_timedelta(rows["p75_days"], unit="D")
    rows["landmark_ts"] = rows["create_ts"] + pd.to_timedelta(rows["landmark_days"], unit="D")
    rows["row"] = np.arange(len(rows))
    keep = rows["label"].notna() & (rows["horizon"] > 0)
    return rows.loc[keep].reset_index(drop=True)


def rule_hits_before(first_hits: pd.DataFrame, rows: pd.DataFrame) -> BoolArray:
    """True when rule a or b first fired before the item's P75 day (daily snapshots)."""
    hits = first_hits.loc[first_hits["rule"].isin(RULES_THAT_PREVENT)]
    first = hits.groupby("case_id")["first_hit_ts"].min()
    when = rows["case_id"].map(first)
    return (when.notna() & (when < rows["deadline_ts"])).to_numpy(dtype=bool)


def _subset(data: LandmarkData, positions: npt.NDArray[np.int64]) -> LandmarkData:
    return replace(data, evaluate=data.evaluate.iloc[positions].reset_index(drop=True))


def fold_alarm_sets(
    events: pd.DataFrame, fold: int, models: dict[str, str], first_hits: pd.DataFrame
) -> list[AlarmSet]:
    """Alarm sets per landmark. Fold 2 sees only data before T (tuning); fold 3 follows its
    items to the log's end and keeps those whose P75 day falls inside the log (B4)."""
    cutoff = FOLD_CUTOFFS[fold]
    created = first_hits["created_from"]
    if len(created) and (created > cutoff).any():
        msg = "rule hits start after the fold cutoff: rerun p2p.rules.first_hits"
        raise ValueError(msg)
    before_t = events_before_split(events)
    thresholds, _ = learn_thresholds(before_t, cutoff)
    if fold == TUNE_FOLD:
        as_of_t = outcomes_as_of(before_t, SPLIT_CUTOFF)
        train_out, eval_out = split_fold(outcomes_as_of(before_t, cutoff), as_of_t, cutoff)
        eval_events, label_end = before_t, SPLIT_CUTOFF
    else:
        train_all = outcomes_as_of(before_t, cutoff)
        train_out = train_all.loc[train_all["item_category"].isin(THREE_WAY)].reset_index(drop=True)
        full = outcomes_full_log(events)
        eval_out = full.loc[
            full["item_category"].isin(THREE_WAY) & (full["po_first_create_ts"] >= cutoff)
        ].reset_index(drop=True)
        system = ~events["activity"].str.startswith("Vendor creates")
        eval_events = events
        label_end = events.loc[system, "timestamp"].max() + pd.Timedelta(seconds=1)
    # one label table: the outcome of each evaluation item, and (known before each Create)
    # the input of the vendor's slow rate, as in the model runs
    labels = slow_labels(eval_events, thresholds, as_of=label_end)
    feature_labels = vendor_labels(eval_events, labels)
    train_events = before_t.loc[before_t["timestamp"] < cutoff].reset_index(drop=True)
    vendor_of = eval_events.drop_duplicates("case_id").set_index("case_id")["vendor"]
    sets: list[AlarmSet] = []
    for landmark in ft.LANDMARKS:
        data = build_landmark_data(
            train_events, train_out, eval_events, eval_out, feature_labels, landmark
        )
        rows = eligible_rows(data, eval_out, labels, thresholds)
        data = _subset(data, rows["row"].to_numpy(dtype=np.int64))
        horizon = rows["horizon"].to_numpy(dtype=float)
        p_slow = {
            model: slow_probability(model, data, horizon)
            for model in sorted({"km", models[landmark]})
        }
        sets.append(
            AlarmSet(
                fold,
                landmark,
                rows["case_id"],
                p_slow,
                rows["label"].to_numpy(dtype=float) == 1.0,
                rule_hits_before(first_hits, rows),
                rows["landmark_ts"],
                rows["case_id"].map(vendor_of),
                np.expm1(data.evaluate["log_value"].to_numpy(dtype=float)),
            )
        )
    return sets


# --- evaluation --------------------------------------------------------------------------------

POLICY_COLUMNS = [
    "landmark",
    "model",
    "threshold",
    "n_items",
    "n_slow",
    "policy",
    "n_interventions",
    "minutes",
    "minutes_saved_vs_none",
    "eur",
    "thb",
    "precision",
    "recall",
    "alarms_per_day",
]


def policy_rows(
    alarm_set: AlarmSet, model: str, threshold: float, params: CostParams
) -> list[dict[str, object]]:
    p = alarm_set.p_slow[model]
    model_alarm = p > threshold
    policies = {
        "none": np.zeros(len(p), dtype=bool),
        "rules only": alarm_set.rule_hit,
        "model only": model_alarm,
        "model + rules": model_alarm | alarm_set.rule_hit,
    }
    none_cost = policy_cost(alarm_set.slow, policies["none"], params)
    span = alarm_set.landmark_ts.max() - alarm_set.landmark_ts.min()
    days = max(span / pd.Timedelta(days=1), 1.0)
    rows: list[dict[str, object]] = []
    for name, intervene in policies.items():
        minutes = policy_cost(alarm_set.slow, intervene, params)
        hits = int((intervene & alarm_set.slow).sum())
        rows.append(
            {
                "landmark": alarm_set.landmark,
                "model": model,
                "threshold": threshold,
                "n_items": len(p),
                "n_slow": int(alarm_set.slow.sum()),
                "policy": name,
                "n_interventions": int(intervene.sum()),
                "minutes": minutes,
                "minutes_saved_vs_none": none_cost - minutes,
                "eur": minutes * EUR_PER_MINUTE,
                "thb": minutes * THB_PER_MINUTE,
                "precision": hits / intervene.sum() if intervene.any() else float("nan"),
                "recall": hits / alarm_set.slow.sum() if alarm_set.slow.any() else float("nan"),
                "alarms_per_day": float((model_alarm.sum() if "model" in name else 0) / days),
            }
        )
    return rows


def saving_over_rules(
    alarm_set: AlarmSet, model: str, params: CostParams, threshold: float
) -> float:
    """Minutes saved by "model + rules" over "rules only" (> 0 = the model adds value)."""
    p = alarm_set.p_slow[model]
    rules = policy_cost(alarm_set.slow, alarm_set.rule_hit, params)
    both = policy_cost(alarm_set.slow, (p > threshold) | alarm_set.rule_hit, params)
    return rules - both


SENSITIVITY_COLUMNS = [
    "landmark",
    "model",
    "alarm_minutes",
    "ratio",
    "effectiveness",
    "compensation",
    "threshold",
    "saving_vs_rules",
]


def sensitivity(alarm_set: AlarmSet, model: str) -> list[dict[str, object]]:
    """D7 grid on the report fold, threshold = the cost-optimal q* of each cell (assumes the
    probabilities are calibrated; the tuned base-case threshold is reported separately)."""
    rows: list[dict[str, object]] = []
    for alarm in ALARM_MINUTES:
        for ratio in sorted({*RATIOS, *CHECK_RATIOS}):
            for effectiveness in EFFECTIVENESS:
                for compensation in (0.0, alarm / 2.0):
                    params = CostParams(alarm, ratio * alarm, effectiveness, compensation)
                    threshold = analytic_threshold(params)
                    rows.append(
                        {
                            "landmark": alarm_set.landmark,
                            "model": model,
                            "alarm_minutes": alarm,
                            "ratio": ratio,
                            "effectiveness": effectiveness,
                            "compensation": compensation,
                            "threshold": threshold,
                            "saving_vs_rules": saving_over_rules(
                                alarm_set, model, params, threshold
                            ),
                        }
                    )
    return rows


def sign_holds(grid: pd.DataFrame) -> dict[str, str]:
    """D7 check per landmark: in ratio 2-6 x effectiveness 0.25-0.75 (base minutes, no
    compensation) the sign of the saving must not flip; else report where the model pays."""
    base = CostParams()
    region = grid.loc[
        (grid["alarm_minutes"] == base.alarm)
        & (grid["compensation"] == 0.0)
        & grid["ratio"].isin(CHECK_RATIOS)
    ]
    verdicts: dict[str, str] = {}
    for landmark, group in region.groupby("landmark", sort=True):
        positive = group["saving_vs_rules"] > 0
        if positive.all():
            verdicts[str(landmark)] = "model + rules beats rules in the whole region"
        elif not positive.any():
            verdicts[str(landmark)] = "rules alone are never beaten in the region"
        else:
            pays = group.loc[positive, ["ratio", "effectiveness"]]
            cells = ", ".join(f"{r:g}x/{e:g}" for r, e in pays.itertuples(index=False))
            verdicts[str(landmark)] = (
                f"sign flips: the model pays only at ratio/effectiveness {cells}"
            )
    return verdicts


def breakeven_ratio(alarm_set: AlarmSet, model: str, effectiveness: float = 0.5) -> float:
    """D6: smallest slow/alarm cost ratio from which "model + rules" beats "rules only"
    (base alarm minutes, cost-optimal threshold). NaN = not within 20x."""
    for ratio in BREAKEVEN_RATIOS:
        params = CostParams(slow=ratio * CostParams().alarm, effectiveness=effectiveness)
        threshold = analytic_threshold(params)
        if threshold < 1.0 and saving_over_rules(alarm_set, model, params, threshold) > 0:
            return float(ratio)
    return float("nan")
