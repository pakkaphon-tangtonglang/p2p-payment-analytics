"""Alarms when chasing cannot speed up an item paid on long contract terms (decision E5).

The alarm cost (D5-D7) assumes a check turns a slow item into a normal one half of the time.
That cannot hold for a vendor that is slow on most of its items: there "slow" is its payment
terms, and paying before terms is not an AP goal. Here a vendor is "usually slow" when its
smoothed slow rate, from labels known before the item's Create (the model feature
vendor_slow_rate), is at least a cutoff. Only slow items of other vendors count as fixable.
"""

import numpy as np
import numpy.typing as npt

from p2p.ml.alarms import AlarmSet, CostParams, policy_cost

BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]

USUALLY_SLOW_CUTOFFS = (0.3, 0.5, 0.7)  # 0.5 = the base case: slow on most of its items


def terms_policy_rows(
    alarm_set: AlarmSet,
    model: str,
    threshold: float,
    usually_slow: BoolArray,
    params: CostParams,
) -> list[dict[str, object]]:
    """Minutes saved over no alarms, counting a slow item as fixable (B4) or only when its
    vendor is not usually slow (E5); policies with and without skipping usually-slow vendors."""
    model_alarm = alarm_set.p_slow[model] > threshold
    policies = {
        "rules only": alarm_set.rule_hit,
        "model + rules": model_alarm | alarm_set.rule_hit,
        "model + rules, skip usually-slow vendors": (model_alarm | alarm_set.rule_hit)
        & ~usually_slow,
    }
    fixable = {
        "every slow item (B4)": alarm_set.slow,
        "slow, vendor not usually slow (E5)": alarm_set.slow & ~usually_slow,
    }
    none = np.zeros(len(usually_slow), dtype=bool)
    rows: list[dict[str, object]] = []
    for counting, slow in fixable.items():
        none_cost = policy_cost(slow, none, params)
        for name, intervene in policies.items():
            rows.append(
                {
                    "landmark": alarm_set.landmark,
                    "model": model,
                    "threshold": threshold,
                    "slow_counted": counting,
                    "policy": name,
                    "n_interventions": int(intervene.sum()),
                    "share_to_usually_slow": float(usually_slow[intervene].mean())
                    if intervene.any()
                    else float("nan"),
                    "minutes_saved_vs_none": none_cost - policy_cost(slow, intervene, params),
                }
            )
    return rows
