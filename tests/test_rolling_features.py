import datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

from saturn.data import DataPreprocessor
from saturn.preprocessing import DataSchema, RollingFeatures


def test_polars_rolling_features_match_the_characterized_pandas_output():
    timestamps = [
        datetime.datetime(2024, 1, day, tzinfo=datetime.UTC)
        for day in range(1, 8)
    ]
    values = [1.0, 4.0, 2.0, 8.0, 5.0, 9.0, 3.0]
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps),
            "wind": values,
            "spread": [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        }
    )
    legacy_features, _, _ = DataPreprocessor(
        raw,
        holidays=[],
        use_time_features=False,
        use_periodic_features=False,
        use_rolling_features=True,
        rolling_columns=["wind"],
        window_sizes=[3, 4],
    ).preprocess()

    schema = DataSchema(base_features=("wind",))
    generator = RollingFeatures(columns=["wind"], windows=[3, 4])
    generated = (
        pl.DataFrame(
            {
                "date": timestamps,
                "wind": values,
                "spread": raw["spread"].tolist(),
            }
        )
        .lazy()
        .with_columns(generator.expressions(schema))
        .drop_nulls(subset=generator.output_columns(schema))
        .collect()
    )

    for name in generator.output_columns(schema):
        np.testing.assert_allclose(
            generated[name].to_numpy(),
            legacy_features[name].to_numpy(),
        )


def test_rolling_features_require_a_complete_window():
    schema = DataSchema(base_features=("wind",))
    generator = RollingFeatures(columns=("wind",), windows=(3,))
    generated = (
        pl.DataFrame(
            {
                "date": [
                    datetime.datetime(2024, 1, 1),
                    datetime.datetime(2024, 1, 2),
                    datetime.datetime(2024, 1, 3),
                ],
                "wind": [1.0, 2.0, 3.0],
            }
        )
        .lazy()
        .with_columns(generator.expressions(schema))
        .collect()
    )

    for name in generator.output_columns(schema):
        assert generated[name].null_count() == 2
    assert generated["wind_rolling_mean_3"].to_list() == [None, None, 2.0]
    assert generated["wind_rolling_std_3"].to_list() == [None, None, 1.0]


def test_rolling_features_are_time_ordered_and_partitioned_by_entity():
    schema = DataSchema(
        metadata=("date", "spread", "market"),
        base_features=("wind",),
        entities=("market",),
    )
    generator = RollingFeatures(
        columns=("wind",),
        windows=(2,),
        statistics=("mean",),
    )
    source = pl.DataFrame(
        {
            "date": [
                datetime.datetime(2024, 1, 2),
                datetime.datetime(2024, 1, 1),
                datetime.datetime(2024, 1, 2),
                datetime.datetime(2024, 1, 1),
            ],
            "market": ["A", "A", "B", "B"],
            "wind": [20.0, 10.0, 200.0, 100.0],
        }
    )

    generated = source.lazy().with_columns(generator.expressions(schema)).collect()

    assert generator.required_columns(schema) == ("date", "market", "wind")
    assert generated["wind_rolling_mean_2"].to_list() == [15.0, None, 150.0, None]


@pytest.mark.parametrize("windows", [(), (0,), (-1,), (True,), (2, 2)])
def test_rolling_features_reject_invalid_windows(windows):
    with pytest.raises(ValueError):
        RollingFeatures(columns=("wind",), windows=windows)


def test_rolling_features_reject_unknown_statistics():
    with pytest.raises(ValueError, match="Unsupported rolling statistics"):
        RollingFeatures(
            columns=("wind",),
            windows=(3,),
            statistics=("mean", "variance"),
        )
