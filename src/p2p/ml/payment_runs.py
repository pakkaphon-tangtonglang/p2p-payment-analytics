"""Will an open item be paid in this week's payment run? (weekly snapshots)

The log pays in runs: about 75% of Clear Invoice events fall on a Thursday and about 90% on
roughly 33 run days. So "which day will it be paid" is really "which run", and the question
accounts payable can act on is: before this week's run, which open items will be paid in it,
and which will miss it.

- Snapshot = every Wednesday 00:00 UTC. Population = 3-way items created before the snapshot,
  not paid and not deleted before it (C2 scope).
- Label = paid (the payment outcome of the cases table, B3) in the 7 days from the snapshot.
- Features use only what is known at the snapshot: the item's first GR / IR before it, its
  age, its static attributes from the first Create, the vendor's mean log IR-to-payment
  lag over items paid strictly before the snapshot ("implied payment terms"), and the run
  calendar: how many items were paid in each of the last 4 weeks, and the day of the month.
- Train = snapshots whose 7-day window ends before T, on events and outcomes known at T;
  test = snapshots from T on, on the full log.
- Baseline = the paid share per state cell (category x has GR x has IR x weeks since IR)
  learned on train: does a model add anything beyond the item's state?
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from p2p.ml.features import TIMESTAMP_DTYPE

FloatArray = npt.NDArray[np.float64]

SECONDS_PER_DAY = 86400.0
WINDOW = pd.Timedelta(days=7)
GR = "Record Goods Receipt"
IR = "Record Invoice Receipt"
DELETE = "Delete Purchase Order Item"
REACTIVATE = "Reactivate Purchase Order Item"
CREATE = "Create Purchase Order Item"
TERMS_SMOOTHING = 20.0  # pseudo-items of the overall mean, as the GR-lag feature
MAX_WEEKS_SINCE_IR = 12  # baseline cells: 12+ weeks share one cell
CATEGORICAL = ["item_category", "spend_area", "document_type", "company"]
NUMERIC = [
    "days_since_create",
    "has_gr",
    "days_since_gr",
    "has_ir",
    "days_since_ir",
    "log_value",
    "vendor_terms",
    "vendor_terms_seen",
    *[f"paid_share_week_minus_{k}" for k in (1, 2, 3, 4)],
    "day_of_month",
]
RECENT_WEEKS = (1, 2, 3, 4)
FEATURES = [*CATEGORICAL, *NUMERIC]


def wednesdays(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    """Every Wednesday 00:00 UTC from `first` to `last` (inclusive)."""
    return [pd.Timestamp(day) for day in pd.date_range(first, last, freq="W-WED", tz="UTC")]


def first_times(events: pd.DataFrame) -> pd.DataFrame:
    """One row per case: first GR and IR timestamps (NaT when none) and the static attributes
    of the first Create. Deletes are not final (D-B3): see delete_marks."""
    wanted = events.loc[events["activity"].isin([GR, IR])]
    first = wanted.groupby(["case_id", "activity"])["timestamp"].min().reset_index()
    wide = first.pivot_table(
        index="case_id", columns="activity", values="timestamp", aggfunc="first"
    ).reindex(columns=[GR, IR])
    wide.columns = ["gr_ts", "ir_ts"]
    creates = events.loc[events["activity"] == CREATE].sort_values(["timestamp", "event_seq"])
    static = creates.drop_duplicates("case_id").set_index("case_id")
    attributes = pd.DataFrame(
        {
            "vendor": static["vendor"],
            "spend_area": static["spend_area"].fillna("").astype(str),
            "document_type": static["document_type"].astype(str),
            "company": static["company"].astype(str),
            "log_value": np.log1p(static["net_worth_eur"].clip(lower=0).astype(float)),
        }
    )
    out = attributes.join(wide, how="left")
    for column in ("gr_ts", "ir_ts"):
        out[column] = out[column].astype(TIMESTAMP_DTYPE)
    return out.rename_axis("case_id").reset_index()


def paid_times(outcomes: pd.DataFrame) -> pd.DataFrame:
    """case_id, item_category, create_ts, purchasing_document, paid_ts (NaT = not paid)."""
    paid = outcomes["event"].to_numpy(dtype=bool)
    create = outcomes["create_ts"].astype(TIMESTAMP_DTYPE)
    paid_ts = create + pd.to_timedelta(outcomes["duration_days"].astype(float), unit="D")
    return pd.DataFrame(
        {
            "case_id": outcomes["case_id"].to_numpy(),
            "purchasing_document": outcomes["purchasing_document"].to_numpy(),
            "item_category": outcomes["item_category"].to_numpy(),
            "create_ts": create.to_numpy(),
            "paid_ts": paid_ts.where(paid).astype(TIMESTAMP_DTYPE).to_numpy(),
        }
    )


def terms_history(items: pd.DataFrame, paid: pd.DataFrame) -> pd.DataFrame:
    """vendor, paid_ts, log_lag = log1p(days from first IR to payment) of paid items."""
    merged = paid.dropna(subset=["paid_ts"]).merge(
        items[["case_id", "vendor", "ir_ts"]], on="case_id", how="inner", validate="one_to_one"
    )
    merged = merged.dropna(subset=["ir_ts"])
    days = (merged["paid_ts"] - merged["ir_ts"]).dt.total_seconds() / SECONDS_PER_DAY
    return pd.DataFrame(
        {
            "vendor": merged["vendor"].to_numpy(),
            "paid_ts": merged["paid_ts"].astype(TIMESTAMP_DTYPE).to_numpy(),
            "log_lag": np.log1p(days.clip(lower=0.0).to_numpy(dtype=float)),
        }
    )


def vendor_terms_before(
    queries: pd.DataFrame, history: pd.DataFrame, prior: float
) -> tuple[pd.Series, pd.Series]:
    """Per query (vendor, at_ts): the vendor's smoothed mean log IR-to-payment lag over items
    paid strictly before at_ts, and how many items that mean is built on."""
    known = history.sort_values("paid_ts", kind="stable").reset_index(drop=True)
    known["paid_ts"] = known["paid_ts"].astype(TIMESTAMP_DTYPE)
    grouped = known.groupby("vendor", sort=False)
    known["seen"] = grouped.cumcount() + 1
    known["lag_sum"] = grouped["log_lag"].cumsum()
    ordered = queries.reset_index(drop=True).assign(row=lambda q: np.arange(len(q)))
    ordered["at_ts"] = ordered["at_ts"].astype(TIMESTAMP_DTYPE)
    ordered = ordered.sort_values("at_ts", kind="stable")
    merged = pd.merge_asof(
        ordered,
        known[["vendor", "paid_ts", "seen", "lag_sum"]],
        left_on="at_ts",
        right_on="paid_ts",
        by="vendor",
        allow_exact_matches=False,
        direction="backward",
    )
    seen = merged["seen"].fillna(0.0).to_numpy(dtype=float)
    total = merged["lag_sum"].fillna(0.0).to_numpy(dtype=float)
    mean = (total + TERMS_SMOOTHING * prior) / (seen + TERMS_SMOOTHING)
    index = pd.Index(merged["row"].to_numpy())
    terms = pd.Series(mean, index=index).sort_index().reset_index(drop=True)
    count = pd.Series(seen, index=index).sort_index().reset_index(drop=True)
    return terms, count


def recent_run_sizes(snapshot: pd.Timestamp, paid: pd.DataFrame) -> dict[str, float]:
    """Run calendar known at the snapshot: items paid in each of the last weeks, as a share of
    all items paid in those weeks (0.25 each when every week was the same size)."""
    paid_ts = paid["paid_ts"].dropna()
    counts = {
        k: int(((paid_ts >= snapshot - k * WINDOW) & (paid_ts < snapshot - (k - 1) * WINDOW)).sum())
        for k in RECENT_WEEKS
    }
    total = max(sum(counts.values()), 1)
    return {f"paid_share_week_minus_{k}": counts[k] / total for k in RECENT_WEEKS}


def _days(later: pd.Timestamp, earlier: pd.Series) -> pd.Series:
    return (later - earlier).dt.total_seconds() / SECONDS_PER_DAY


def delete_marks(events: pd.DataFrame) -> pd.DataFrame:
    """case_id, timestamp, event_seq, is_delete for every Delete and Reactivate, in log order."""
    marks = events.loc[events["activity"].isin([DELETE, REACTIVATE])]
    out = marks[["case_id", "timestamp", "event_seq"]].copy()
    out["is_delete"] = (marks["activity"] == DELETE).to_numpy()
    return out.sort_values(["case_id", "timestamp", "event_seq"]).reset_index(drop=True)


def deleted_before(marks: pd.DataFrame, snapshot: pd.Timestamp) -> set[str]:
    """Cases deleted at `snapshot`: their latest Delete/Reactivate before it is a Delete (D-B3:
    a delete is a flag that can be undone, and 319 items were reactivated)."""
    known = marks.loc[marks["timestamp"] < snapshot]
    latest = known.drop_duplicates("case_id", keep="last")
    return set(latest.loc[latest["is_delete"], "case_id"].astype(str))


def snapshot_rows(
    snapshot: pd.Timestamp,
    paid: pd.DataFrame,
    items: pd.DataFrame,
    history: pd.DataFrame,
    prior: float,
    marks: pd.DataFrame,
) -> pd.DataFrame:
    """Open items at `snapshot`, their features (known before it) and the 7-day label."""
    frame = paid.merge(items, on="case_id", how="inner", validate="one_to_one")
    open_now = (
        (frame["create_ts"] < snapshot)
        & ~(frame["paid_ts"] < snapshot)
        & ~frame["case_id"].isin(deleted_before(marks, snapshot))
    )
    rows = frame.loc[open_now].reset_index(drop=True)
    has_gr = rows["gr_ts"] < snapshot
    has_ir = rows["ir_ts"] < snapshot
    terms, seen = vendor_terms_before(
        pd.DataFrame({"vendor": rows["vendor"], "at_ts": snapshot}), history, prior
    )
    paid_in_window = (rows["paid_ts"] >= snapshot) & (rows["paid_ts"] < snapshot + WINDOW)
    calendar = recent_run_sizes(snapshot, paid)
    return pd.DataFrame(
        {
            "snapshot": snapshot,
            "case_id": rows["case_id"],
            "purchasing_document": rows["purchasing_document"],
            "item_category": rows["item_category"],
            "spend_area": rows["spend_area"],
            "document_type": rows["document_type"],
            "company": rows["company"],
            "days_since_create": _days(snapshot, rows["create_ts"]),
            "has_gr": has_gr.astype(float),
            "days_since_gr": _days(snapshot, rows["gr_ts"]).where(has_gr),
            "has_ir": has_ir.astype(float),
            "days_since_ir": _days(snapshot, rows["ir_ts"]).where(has_ir),
            "log_value": rows["log_value"],
            "vendor_terms": terms.to_numpy(),
            "vendor_terms_seen": seen.to_numpy(),
            **{name: share for name, share in calendar.items()},
            "day_of_month": float(snapshot.day),
            "paid_this_run": paid_in_window.to_numpy(dtype=bool),
        }
    )


def state_cell(rows: pd.DataFrame) -> pd.Series:
    """category | has GR | has IR | whole weeks since IR (capped): the baseline's cell."""
    weeks = (rows["days_since_ir"] // 7).clip(upper=MAX_WEEKS_SINCE_IR)
    weeks_text = weeks.astype("Int64").astype(str).replace("<NA>", "-")
    return (
        rows["item_category"].astype(str)
        + "|"
        + rows["has_gr"].astype(int).astype(str)
        + "|"
        + rows["has_ir"].astype(int).astype(str)
        + "|"
        + weeks_text
    )


@dataclass(frozen=True)
class StateBaseline:
    rates: pd.Series  # cell -> paid share on train
    overall: float

    def predict(self, rows: pd.DataFrame) -> FloatArray:
        mapped = state_cell(rows).map(self.rates).fillna(self.overall)
        return mapped.to_numpy(dtype=float)


def fit_state_baseline(train: pd.DataFrame) -> StateBaseline:
    label = train["paid_this_run"].astype(float)
    rates = label.groupby(state_cell(train)).mean()
    return StateBaseline(rates, float(label.mean()))


def as_model_input(rows: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """FEATURES with the categorical columns coded on the train's levels (unseen -> NaN)."""
    out = rows[FEATURES].copy()
    for column in CATEGORICAL:
        out[column] = pd.Categorical(rows[column].astype(str), categories=categories[column])
    return out
