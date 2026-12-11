"""dynamic_intervals_backtest.fold_weeks: no fold sees an outcome its test week could not."""

import pandas as pd
import pytest

from p2p.ml.dynamic_intervals_backtest import fold_weeks

FIRST = pd.Timestamp("2018-02-07T00:00:00Z")
WEEK = pd.Timestamp("2018-07-11T00:00:00Z")


def test_every_train_and_calibration_week_is_fully_followed_by_the_test_week() -> None:
    train, cal = fold_weeks(WEEK, FIRST)
    assert all(week + pd.Timedelta(days=90) <= WEEK for week in [*train, *cal])
    assert cal == [pd.Timestamp("2018-04-04T00:00:00Z"), pd.Timestamp("2018-04-11T00:00:00Z")]
    assert train[0] == FIRST
    assert train[-1] == pd.Timestamp("2018-03-28T00:00:00Z")
    assert not set(train) & set(cal)


def test_a_fold_with_too_little_training_is_refused() -> None:
    with pytest.raises(ValueError, match="train weeks"):
        fold_weeks(pd.Timestamp("2018-05-30T00:00:00Z"), FIRST)
