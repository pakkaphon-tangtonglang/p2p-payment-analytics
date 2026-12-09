"""Worklist rules a, b, d (sql/06) against tests/fixtures/golden_worklist.csv, plus guardrail 6b."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from p2p.rules.worklist import RULE_COLUMNS, build_worklist

FIXTURES = Path(__file__).parent / "fixtures"

# tests/fixtures/golden_params.md: P90 before-GR 100, after-GR not reached -> 180 (D-B4)
GOLDEN_THRESHOLDS = pd.DataFrame(
    {
        "item_category": ["3-way match, invoice before GR", "3-way match, invoice after GR"],
        "p75_days": [60.0, 70.0],
        "p90_days": [100.0, 180.0],
    }
)
BEFORE_GR = "3-way match, invoice before GR"
AFTER_GR = "3-way match, invoice after GR"
# D-D1: the categories each rule applies to (guardrail 6b: a must-fire case in each)
RULE_CATEGORIES = {
    "rule_a": [BEFORE_GR],
    "rule_b": [BEFORE_GR],
    "rule_d": [BEFORE_GR, AFTER_GR],
}


def _golden_events() -> pd.DataFrame:
    events = pd.read_csv(FIXTURES / "golden_events.csv", dtype=str)
    events["event_seq"] = events["event_seq"].astype(int)
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    return events


def _expected() -> pd.DataFrame:
    rows = pd.read_csv(FIXTURES / "golden_worklist.csv", dtype=str)
    for column in RULE_COLUMNS:
        rows[column] = rows[column] == "True"
    categories = _golden_events().groupby("case_id")["item_category"].first()
    rows["item_category"] = rows["case_id"].map(categories)
    return rows


def _hits(values: pd.Series) -> pd.Series:
    """Rule column after a left merge: missing (case not in the snapshot) = no hit."""
    return values.astype("boolean").fillna(False).astype(bool)


def _rules_at(events: pd.DataFrame, as_of: str) -> pd.DataFrame:
    with duckdb.connect() as con:
        return build_worklist(con, events, pd.Timestamp(as_of), GOLDEN_THRESHOLDS)


@pytest.fixture(scope="module")
def actual() -> pd.DataFrame:
    """One row per fixture (case_id, as_of) with the rule columns the code produced."""
    events = _golden_events()
    expected = _expected()
    frames: list[pd.DataFrame] = []
    for as_of in expected["as_of"].unique():
        hits = _rules_at(events, str(as_of))
        hits.insert(1, "as_of", as_of)
        frames.append(hits)
    snapshot = pd.concat(frames, ignore_index=True)
    return expected[["case_id", "as_of"]].merge(snapshot, on=["case_id", "as_of"], how="left")


def test_every_fixture_row_is_in_its_snapshot(actual: pd.DataFrame) -> None:
    missing = actual.loc[actual["rule_a"].isna(), ["case_id", "as_of"]]
    # a case created at or after as_of is outside the snapshot: every rule must then be False
    expected = _expected().merge(missing, on=["case_id", "as_of"])
    assert not expected[RULE_COLUMNS].to_numpy().any()


@pytest.mark.parametrize("column", RULE_COLUMNS)
def test_rule_matches_fixture(actual: pd.DataFrame, column: str) -> None:
    expected = _expected()
    got = _hits(actual[column])
    wrong = expected.loc[got.to_numpy() != expected[column].to_numpy(), ["case_id", "as_of"]]
    assert wrong.empty, f"{column} differs from golden_worklist.csv at:\n{wrong}"


@pytest.mark.parametrize("column", RULE_COLUMNS)
def test_fixture_has_must_fire_and_must_not_fire_per_category(column: str) -> None:
    """Guardrail 6b: a rule that silently never fires for a category would still pass."""
    expected = _expected()
    for category in RULE_CATEGORIES[column]:
        values = set(expected.loc[expected["item_category"] == category, column])
        assert values == {True, False}, f"{column} needs a True and a False row for {category}"


@pytest.mark.parametrize("column", RULE_COLUMNS)
def test_rule_never_fires_outside_its_categories(actual: pd.DataFrame, column: str) -> None:
    expected = _expected()
    outside = ~expected["item_category"].isin(RULE_CATEGORIES[column])
    assert not _hits(actual.loc[outside.to_numpy(), column]).any()


def test_events_after_as_of_do_not_change_the_hits() -> None:
    """A snapshot uses only what was known before as_of (no leakage from the future)."""
    events = _golden_events()
    for as_of in _expected()["as_of"].unique():
        cut = pd.Timestamp(str(as_of))
        known = events.loc[events["timestamp"] < cut].reset_index(drop=True)
        full = _rules_at(events, str(as_of))
        only_known = _rules_at(known, str(as_of))
        pd.testing.assert_frame_equal(full, only_known)
