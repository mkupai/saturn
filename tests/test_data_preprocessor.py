import datetime

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from saturn.data import DataPreprocessor


def test_default_preprocessing_preserves_input_and_builds_expected_dataset():
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2024-01-01 01:00:00",
                    "2024-01-02 00:00:00",
                    "2024-04-01 12:00:00",
                ],
                utc=True,
            ),
            "wind": [10.0, 20.0, 30.0, 40.0],
            "solar": [0.0, 1.0, 2.0, 3.0],
            "spread": [-2.0, 0.0, 2.0, 4.0],
        }
    )
    original = raw.copy(deep=True)

    preprocessor = DataPreprocessor(
        raw,
        holidays=[datetime.date(2024, 1, 1)],
    )

    features, target, metadata = preprocessor.preprocess()

    assert_frame_equal(raw, original)
    assert list(features.columns) == [
        "cos_day",
        "cos_hour",
        "cos_month",
        "cos_quarter",
        "day_of_month",
        "day_of_week",
        "day_of_year",
        "hour",
        "is_holiday",
        "is_weekend",
        "month",
        "quarter",
        "sin_day",
        "sin_hour",
        "sin_month",
        "sin_quarter",
        "solar",
        "week_of_year",
        "wind",
        "year",
    ]
    assert features["hour"].tolist() == [0, 1, 0, 12]
    assert features["is_holiday"].tolist() == [1, 1, 0, 0]
    np.testing.assert_allclose(
        features["sin_hour"],
        [0.0, np.sin(np.pi / 12), 0.0, 0.0],
        atol=1e-12,
    )
    assert_series_equal(
        target,
        pd.Series([0, 0, 1, 1], name="target"),
    )
    assert_frame_equal(metadata, raw[["date", "spread"]])


@pytest.mark.parametrize(
    ("target_type", "expected"),
    [
        ("binary", [0, 0, 0, 1, 1]),
        ("ternary", [-1, 0, 0, 0, 1]),
    ],
)
def test_scalar_target_policies(target_type, expected):
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
            "wind": [1.0, 2.0, 3.0, 4.0, 5.0],
            "spread": [-0.02, -0.01, 0.0, 0.01, 0.02],
        }
    )
    preprocessor = DataPreprocessor(
        raw,
        holidays=[],
        use_time_features=False,
        use_periodic_features=False,
        target_type=target_type,
    )

    features, target, metadata = preprocessor.preprocess()

    assert list(features.columns) == ["wind"]
    assert_series_equal(target, pd.Series(expected, name="target"))
    assert_frame_equal(metadata, raw[["date", "spread"]])


def test_chain_target_uses_the_configured_aggregate_threshold():
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC"),
            "wind": [1.0, 2.0, 3.0, 4.0],
            "spread": [-3.0, -1.0, 1.0, 7.0],
        }
    )
    preprocessor = DataPreprocessor(
        raw,
        holidays=[],
        use_time_features=False,
        use_periodic_features=False,
        target_type="chain",
        threshold_type="mean",
    )

    features, target, metadata = preprocessor.preprocess()

    assert list(features.columns) == ["wind"]
    assert_frame_equal(
        target,
        pd.DataFrame(
            {
                "target_1": [0, 0, 0, 1],
                "target_2": [0, 0, 1, 1],
            }
        ),
    )
    assert_frame_equal(metadata, raw[["date", "spread"]])


def test_lag_and_rolling_features_preserve_alignment_after_missing_rows_are_dropped():
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC"),
            "wind": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "spread": [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        }
    )
    original = raw.copy(deep=True)
    preprocessor = DataPreprocessor(
        raw,
        holidays=[],
        use_time_features=False,
        use_periodic_features=False,
        use_rolling_features=True,
        use_lag_features=True,
        rolling_columns=["wind"],
        lag_columns=["wind"],
        window_sizes=[3],
        lag_sizes=[1],
    )

    features, target, metadata = preprocessor.preprocess()

    assert_frame_equal(raw, original)
    assert features.index.tolist() == [2, 3, 4, 5]
    assert list(features.columns) == [
        "wind",
        "wind_lag_1",
        "wind_rolling_max_3",
        "wind_rolling_mean_3",
        "wind_rolling_median_3",
        "wind_rolling_min_3",
        "wind_rolling_std_3",
    ]
    np.testing.assert_allclose(features["wind_lag_1"], [2.0, 3.0, 4.0, 5.0])
    np.testing.assert_allclose(features["wind_rolling_mean_3"], [2.0, 3.0, 4.0, 5.0])
    np.testing.assert_allclose(features["wind_rolling_std_3"], [1.0, 1.0, 1.0, 1.0])
    assert_series_equal(
        target,
        pd.Series([0, 1, 0, 1], index=[2, 3, 4, 5], name="target"),
    )
    assert_frame_equal(metadata, raw.loc[[2, 3, 4, 5], ["date", "spread"]])


def test_configured_column_names_are_used_for_outputs():
    raw = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
            "temperature": [3.0, 4.0, 5.0],
            "price_delta": [-1.0, 0.0, 1.0],
        }
    )
    preprocessor = DataPreprocessor(
        raw,
        holidays=[],
        use_time_features=False,
        use_periodic_features=False,
        date_col="timestamp",
        spread_col="price_delta",
        target_col="label",
        drop_cols=["timestamp", "price_delta", "label"],
    )

    features, target, metadata = preprocessor.preprocess()

    assert list(features.columns) == ["temperature"]
    assert_series_equal(target, pd.Series([0, 0, 1], name="label"))
    assert_frame_equal(metadata, raw[["timestamp", "price_delta"]])
