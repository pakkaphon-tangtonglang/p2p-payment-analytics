"""Landmark features (PLAN "DS: Features", decision log C3 and C5).

One row per item that reached the landmark in the events given. Every feature uses only
events at or before the landmark event, ordered by (timestamp, event_seq) (B9 2.6):
- L0 = the item's first Create, L1 = its first GR, L2 = its first IR.
- Activity features come from an allowlist (C5). "Vendor creates ...", Clear Invoice and
  Delete/Reactivate never feed a feature: the vendor's document date leaks the invoice
  before the system knows it, CI is the outcome, and deletes are handled by B3.
- No continuous date feature (C3). The one calendar feature is the IR weekday at L2
  (Europe/Amsterdam). Durations such as Create -> GR are allowed: they are not dates.

The caller passes events already cut at the set's cutoff, so a train set never sees its
validation period.
"""

import numpy as np
import pandas as pd

CREATE = "Create Purchase Order Item"
GOODS_RECEIPT = "Record Goods Receipt"
INVOICE_RECEIPT = "Record Invoice Receipt"
LANDMARK_ACTIVITY = {"L0": CREATE, "L1": GOODS_RECEIPT, "L2": INVOICE_RECEIPT}
LANDMARKS = tuple(LANDMARK_ACTIVITY)

AMSTERDAM = "Europe/Amsterdam"
MIN_PREVALENCE = 0.01  # C5: an activity seen in < 1% of the landmark's train set is not used
GR_LAG_SMOOTHING = 20.0  # pseudo-count pulling a vendor's mean GR lag toward the prior
SECONDS_PER_DAY = 86_400.0
SRM_PREFIX = "SRM: "
TIMESTAMP_DTYPE = "datetime64[ns, UTC]"

# C5 allowlist: feature -> (activities it counts, first landmark it is allowed at).
# A flag is "count > 0"; a count stays a count.
ACTIVITY_FEATURES: dict[str, tuple[tuple[str, ...], str]] = {
    "has_requisition": (("Create Purchase Requisition Item",), "L0"),
    "from_srm": ((), "L0"),  # every activity starting with SRM_PREFIX
    "order_confirmed": (("Receive Order Confirmation",), "L1"),
    "quantity_changes": (("Change Quantity",), "L1"),
    "price_changes": (("Change Price",), "L1"),
    "approval_changed": (("Change Approval for Purchase Order",), "L1"),
    "has_ses": (("Record Service Entry Sheet",), "L1"),
}
FLAG_FEATURES = ("has_requisition", "from_srm", "order_confirmed", "approval_changed", "has_ses")

# Never a feature input (C5). A test injects them and checks that nothing changes.
FORBIDDEN_ACTIVITIES = (
    "Vendor creates invoice",
    "Vendor creates debit memo",
    "Clear Invoice",
    "Delete Purchase Order Item",
    "Reactivate Purchase Order Item",
)

# Raw columns per landmark (C3: the model may use nothing else). item_category is the
# strata, vendor feeds the time-aware encoding; the encoder turns the rest into numbers.
CATEGORICAL = ["item_category", "vendor", "document_type", "spend_area", "company"]
L0_FEATURES = [*CATEGORICAL, "log_value", "po_items", "has_requisition", "from_srm"]
L1_FEATURES = [
    *L0_FEATURES,
    "order_confirmed",
    "quantity_changes",
    "price_changes",
    "approval_changed",
    "has_ses",
    "gr_lag_vs_vendor",
]
L2_FEATURES = [*L1_FEATURES, "ir_before_gr", "ir_weekday"]
ALLOWED_FEATURES: dict[str, list[str]] = {"L0": L0_FEATURES, "L1": L1_FEATURES, "L2": L2_FEATURES}


def check_allowed(columns: list[str], landmark: str) -> None:
    """C3: a model input outside the landmark's allowlist is an error, not a warning."""
    extra = sorted(set(columns) - set(ALLOWED_FEATURES[landmark]))
    if extra:
        msg = f"features not allowed at {landmark} (decision log C3/C5): {extra}"
        raise ValueError(msg)


def landmark_anchors(events: pd.DataFrame, landmark: str) -> pd.DataFrame:
    """case_id, anchor_ts, anchor_seq: the item's first landmark event by (time, file order)."""
    if landmark not in LANDMARK_ACTIVITY:
        msg = f"unknown landmark {landmark!r}"
        raise ValueError(msg)
    rows = events.loc[
        events["activity"] == LANDMARK_ACTIVITY[landmark], ["case_id", "timestamp", "event_seq"]
    ]
    first = rows.sort_values(["timestamp", "event_seq"], kind="stable").drop_duplicates("case_id")
    return first.rename(columns={"timestamp": "anchor_ts", "event_seq": "anchor_seq"}).reset_index(
        drop=True
    )


def _at_or_before(
    ts: pd.Series, seq: pd.Series, anchor_ts: pd.Series, anchor_seq: pd.Series
) -> pd.Series:
    return (ts < anchor_ts) | ((ts == anchor_ts) & (seq <= anchor_seq))


def activity_feature_names(activity: pd.Series) -> pd.Series:
    """Map each event to its C5 feature name; anything not allowlisted -> NA."""
    lookup = {name: feature for feature, (names, _) in ACTIVITY_FEATURES.items() for name in names}
    mapped = activity.map(lookup)
    return mapped.mask(activity.str.startswith(SRM_PREFIX), "from_srm")


def activity_features(events: pd.DataFrame, anchors: pd.DataFrame, landmark: str) -> pd.DataFrame:
    """case_id + the C5 activity features allowed at `landmark`, from events up to the anchor."""
    allowed = [
        name
        for name, (_, first) in ACTIVITY_FEATURES.items()
        if LANDMARKS.index(first) <= LANDMARKS.index(landmark)
    ]
    tagged = events.assign(feature=activity_feature_names(events["activity"]))
    tagged = tagged.loc[
        tagged["feature"].isin(allowed), ["case_id", "feature", "timestamp", "event_seq"]
    ]
    merged = tagged.merge(anchors, on="case_id", how="inner", validate="many_to_one")
    keep = _at_or_before(
        merged["timestamp"], merged["event_seq"], merged["anchor_ts"], merged["anchor_seq"]
    )
    out = anchors[["case_id"]].copy()
    kept = merged.loc[keep]
    if not kept.empty:  # pivot_table of no rows loses the case_id index name
        counts = kept.pivot_table(
            index="case_id", columns="feature", values="event_seq", aggfunc="count"
        )
        counts = counts.reindex(columns=allowed).rename_axis(index="case_id", columns=None)
        out = out.merge(counts.reset_index(), on="case_id", how="left", validate="one_to_one")
    out = out.reindex(columns=["case_id", *allowed])
    out[allowed] = out[allowed].fillna(0.0).astype(float)
    for name in allowed:
        if name in FLAG_FEATURES:
            out[name] = (out[name] > 0).astype(float)
    return out


def po_items_at(events: pd.DataFrame, anchors: pd.DataFrame) -> pd.Series:
    """Items of the item's PO created at or before the anchor, in the order of `anchors`.

    Sort Creates and anchors together per PO; at equal (time, seq) the Create goes first,
    so an L0 anchor counts its own Create. A per-PO self-join would be items^2 rows.
    """
    creates = events.loc[
        events["activity"] == CREATE, ["purchasing_document", "timestamp", "event_seq"]
    ].assign(is_create=1.0, order=0, row=-1)
    po = events[["case_id", "purchasing_document"]].drop_duplicates("case_id")
    queries = anchors.merge(po, on="case_id", how="left", validate="one_to_one")
    queries = pd.DataFrame(
        {
            "purchasing_document": queries["purchasing_document"].to_numpy(),
            "timestamp": queries["anchor_ts"].to_numpy(),
            "event_seq": queries["anchor_seq"].to_numpy(),
            "is_create": 0.0,
            "order": 1,
            "row": np.arange(len(queries)),
        }
    )
    stacked = pd.concat([creates, queries], ignore_index=True).sort_values(
        ["purchasing_document", "timestamp", "event_seq", "order"], kind="stable"
    )
    stacked["seen"] = stacked.groupby("purchasing_document")["is_create"].cumsum()
    answers = stacked.loc[stacked["order"] == 1].sort_values("row")
    return pd.Series(answers["seen"].to_numpy(dtype=float), name="po_items")


def first_gr_lags(events: pd.DataFrame) -> pd.DataFrame:
    """case_id, vendor, gr_ts, log_lag = log1p(days from first Create to first GR)."""
    create = landmark_anchors(events, "L0")
    receipt = landmark_anchors(events, "L1")
    vendor = events[["case_id", "vendor"]].drop_duplicates("case_id")
    lags = receipt.merge(create, on="case_id", how="inner", suffixes=("_gr", "_create"))
    lags = lags.merge(vendor, on="case_id", how="left", validate="one_to_one")
    days = (lags["anchor_ts_gr"] - lags["anchor_ts_create"]).dt.total_seconds() / SECONDS_PER_DAY
    return pd.DataFrame(
        {
            "case_id": lags["case_id"].to_numpy(),
            "vendor": lags["vendor"].to_numpy(),
            "gr_ts": lags["anchor_ts_gr"].to_numpy(),
            "gr_seq": lags["anchor_seq_gr"].to_numpy(),
            "log_lag": np.log1p(days.clip(lower=0.0).to_numpy(dtype=float)),
        }
    )


def gr_lag_prior(events: pd.DataFrame) -> float:
    """Mean log GR lag over the items in `events`: the shrinkage target, from train only."""
    lags = first_gr_lags(events)
    if lags.empty:
        msg = "no GR in the events: cannot set the GR-lag prior"
        raise ValueError(msg)
    return float(lags["log_lag"].mean())


def vendor_mean_before(
    queries: pd.DataFrame, history: pd.DataFrame, smoothing: float, prior: float
) -> pd.Series:
    """Per query (vendor, at_ts): the vendor's smoothed mean log GR lag over GRs strictly before
    at_ts. Returned in the order of `queries`."""
    known = history.sort_values("gr_ts", kind="stable").reset_index(drop=True)
    # an empty history comes back as object dtype; parquet / DuckDB may give us not ns
    known["gr_ts"] = known["gr_ts"].astype(TIMESTAMP_DTYPE)
    grouped = known.groupby("vendor", sort=False)
    known["seen"] = grouped.cumcount() + 1
    known["lag_sum"] = grouped["log_lag"].cumsum()
    ordered = queries.reset_index(drop=True).assign(row=lambda q: np.arange(len(q)))
    ordered["at_ts"] = ordered["at_ts"].astype(TIMESTAMP_DTYPE)
    ordered = ordered.sort_values("at_ts", kind="stable")
    merged = pd.merge_asof(
        ordered,
        known[["vendor", "gr_ts", "seen", "lag_sum"]],
        left_on="at_ts",
        right_on="gr_ts",
        by="vendor",
        allow_exact_matches=False,
        direction="backward",
    )
    seen = merged["seen"].fillna(0.0).to_numpy(dtype=float)
    lag_sum = merged["lag_sum"].fillna(0.0).to_numpy(dtype=float)
    mean = pd.Series((lag_sum + smoothing * prior) / (seen + smoothing), index=merged["row"])
    return mean.sort_index().reset_index(drop=True)


def l0_attributes(events: pd.DataFrame) -> pd.DataFrame:
    """case_id + the attributes known at Create, from the first Create row."""
    creates = events.loc[events["activity"] == CREATE]
    first = creates.sort_values(["timestamp", "event_seq"], kind="stable").drop_duplicates(
        "case_id"
    )
    spend = first["spend_area"].fillna("").astype(str)
    return pd.DataFrame(
        {
            "case_id": first["case_id"].to_numpy(),
            "item_category": first["item_category"].to_numpy(),
            "vendor": first["vendor"].to_numpy(),
            "document_type": first["document_type"].to_numpy(),
            "spend_area": spend.where(spend != "", "(missing)").to_numpy(),
            "company": first["company"].to_numpy(),
            "log_value": np.log1p(first["net_worth_eur"].clip(lower=0).to_numpy(dtype=float)),
        }
    )


def _gr_lag_feature(
    events: pd.DataFrame, anchors: pd.DataFrame, prior: float
) -> tuple[pd.Series, pd.Series]:
    """(gr_lag_vs_vendor, gr_seen) per anchor row: own log lag minus the vendor's mean lag
    known before the anchor. 0 when the GR has not happened by the anchor (L2 IR before GR)."""
    lags = first_gr_lags(events)
    own = anchors.merge(lags, on="case_id", how="left", validate="one_to_one")
    seen = own["gr_ts"].notna() & _at_or_before(
        own["gr_ts"], own["gr_seq"], own["anchor_ts"], own["anchor_seq"]
    )
    norm = vendor_mean_before(
        pd.DataFrame({"vendor": own["vendor"], "at_ts": own["anchor_ts"]}),
        lags,
        GR_LAG_SMOOTHING,
        prior,
    )
    gap = own["log_lag"].to_numpy(dtype=float) - norm.to_numpy(dtype=float)
    feature = np.where(seen.to_numpy(dtype=bool), gap, 0.0)
    return pd.Series(feature, name="gr_lag_vs_vendor"), seen.reset_index(drop=True)


def landmark_features(events: pd.DataFrame, landmark: str, gr_prior: float) -> pd.DataFrame:
    """case_id + ALLOWED_FEATURES[landmark] for every item whose landmark event is in `events`.

    `gr_prior` = gr_lag_prior() of the train events (ignored at L0). The caller keeps the
    rows of its landmark set (in_L1 / in_L2) by joining on case_id.
    """
    anchors = landmark_anchors(events, landmark)
    out = anchors[["case_id"]].merge(
        l0_attributes(events), on="case_id", how="left", validate="one_to_one"
    )
    out["po_items"] = po_items_at(events, anchors).to_numpy()
    activities = activity_features(events, anchors, landmark)
    out = out.merge(activities, on="case_id", how="left", validate="one_to_one")
    if landmark in ("L1", "L2"):
        feature, gr_seen = _gr_lag_feature(events, anchors, gr_prior)
        out["gr_lag_vs_vendor"] = feature.to_numpy()
        if landmark == "L2":
            out["ir_before_gr"] = (~gr_seen).astype(float).to_numpy()
            local = anchors["anchor_ts"].dt.tz_convert(AMSTERDAM)
            out["ir_weekday"] = local.dt.dayofweek.to_numpy()  # 0 = Monday
    columns = ["case_id", *ALLOWED_FEATURES[landmark]]
    check_allowed(columns[1:], landmark)
    return out[columns]


def frequent_activity_features(train: pd.DataFrame, landmark: str) -> list[str]:
    """C5: the activity features present in >= 1% of the landmark's train rows."""
    names = [name for name in ACTIVITY_FEATURES if name in ALLOWED_FEATURES[landmark]]
    return [name for name in names if float((train[name] > 0).mean()) >= MIN_PREVALENCE]
