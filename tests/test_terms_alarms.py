"""terms_policy_rows: a slow item of a usually-slow vendor brings no saving when E5 counts."""

import numpy as np
import pandas as pd

from p2p.ml.alarms import AlarmSet, CostParams
from p2p.ml.terms_alarms import terms_policy_rows


def _set() -> AlarmSet:
    # items: 0 slow, usual vendor; 1 slow, usually-slow vendor; 2 not slow
    return AlarmSet(
        fold=3,
        landmark="L1",
        case_id=pd.Series(["a", "b", "c"]),
        p_slow={"aft": np.array([0.9, 0.9, 0.1])},
        slow=np.array([True, True, False]),
        rule_hit=np.array([False, False, False]),
        landmark_ts=pd.Series(pd.to_datetime(["2018-08-01"] * 3, utc=True)),
        vendor=pd.Series(["v1", "v2", "v1"]),
        value_eur=np.ones(3),
    )


def _saved(rows: list[dict[str, object]], counting: str, policy: str) -> object:
    match = [r for r in rows if r["slow_counted"] == counting and r["policy"] == policy]
    assert len(match) == 1
    return match[0]["minutes_saved_vs_none"]


def test_chasing_a_usually_slow_vendor_only_costs_under_e5() -> None:
    usually_slow = np.array([False, True, False])
    rows = terms_policy_rows(_set(), "aft", 0.5, usually_slow, CostParams())
    b4, e5 = "every slow item (B4)", "slow, vendor not usually slow (E5)"
    # two alarms: each 10 min; each fixable slow item saves 0.5 * 30 = 15
    assert _saved(rows, b4, "model + rules") == 2 * 15 - 2 * 10
    assert _saved(rows, e5, "model + rules") == 15 - 2 * 10
    # skipping the usually-slow vendor drops the wasted alarm
    assert _saved(rows, e5, "model + rules, skip usually-slow vendors") == 15 - 10
    share = [r["share_to_usually_slow"] for r in rows if r["policy"] == "model + rules"]
    assert share == [0.5, 0.5]
