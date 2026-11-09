import datetime

import numpy as np
import pytest
from sklearn.model_selection import TimeSeriesSplit

from saturn.model import time_splits


def _days(count):
    start = datetime.datetime(2024, 1, 1)
    return np.array([start + datetime.timedelta(days=day) for day in range(count)])


def test_single_series_matches_time_series_split():
    timestamps = _days(10)

    ours = time_splits(timestamps, n_splits=3, test_size=2)
    sklearn = list(TimeSeriesSplit(n_splits=3, test_size=2).split(np.zeros((10, 1))))

    assert len(ours) == len(sklearn)
    for (train, test), (expected_train, expected_test) in zip(ours, sklearn):
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(test, expected_test)


def test_groups_never_share_a_timestamp_between_train_and_test():
    # Two groups observed at the same 6 timestamps, rows interleaved.
    timestamps = np.repeat(_days(6), 2)

    splits = time_splits(timestamps, n_splits=2, test_size=2)

    for train, test in splits:
        assert set(timestamps[train]).isdisjoint(timestamps[test])
        assert len(test) == 2 * 2  # test_size timestamps x 2 groups
        assert timestamps[train].max() < timestamps[test].min()
    np.testing.assert_array_equal(splits[0][1], [4, 5, 6, 7])
    np.testing.assert_array_equal(splits[1][1], [8, 9, 10, 11])


def test_embargo_leaves_a_gap_before_each_test_fold():
    timestamps = _days(10)

    splits = time_splits(timestamps, n_splits=2, test_size=2, embargo=3)

    # Fold 1 tests days 6-7, so training stops at day 2 (days 3-5 embargoed).
    np.testing.assert_array_equal(splits[0][0], [0, 1, 2])
    np.testing.assert_array_equal(splits[0][1], [6, 7])
    np.testing.assert_array_equal(splits[1][0], [0, 1, 2, 3, 4])


def test_rejects_too_few_timestamps():
    with pytest.raises(ValueError, match="Not enough timestamps"):
        time_splits(_days(5), n_splits=2, test_size=2, embargo=1)
