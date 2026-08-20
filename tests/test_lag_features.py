import datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

from saturn.data import DataPreprocessor
from saturn.preprocessing import DataSchema, LagFeatures


def test_polars_lag_features_match_the_characterized_pandas_output():
    timestamps = [
        datetime.datetime(2024, 1, day, tzinfo=datetime.UTC)
        for day in range(1, 7)
    ]
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps),
            "wind": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "load": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "spread": [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        }
    )
    legacy_features, _, _ = DataPreprocessor(
        raw,
        holidays=[],
        use_time_features=False,
        use_periodic_features=False,
        use_lag_features=True,
        lag_columns=["wind", "load"],
        lag_sizes=[1, 3],
    ).preprocess()

    schema = DataSchema(base_features=("wind", "load"))
    generator = LagFeatures(columns=["wind", "load"], lags=[1, 3])
    generated = (
        pl.DataFrame(
            {
                "date": timestamps,
                "wind": raw["wind"].tolist(),
                "load": raw["load"].tolist(),
                "spread": raw["spread"].tolist(),
            }
        )
        .lazy()
        .with_columns(generator.expressions(schema))
        .drop_nulls(subset=generator.output_columns(schema))
        .collect()
    )

    assert generator.output_columns(schema) == (
        "wind_lag_1",
        "wind_lag_3",
        "load_lag_1",
        "load_lag_3",
    )
    for name in generator.output_columns(schema):
        np.testing.assert_allclose(
            generated[name].to_numpy(),
            legacy_features[name].to_numpy(),
        )


def test_lags_are_time_ordered_and_partitioned_by_entity():
    schema = DataSchema(
        metadata=("date", "spread", "market"),
        base_features=("wind",),
        entities=("market",),
    )
    generator = LagFeatures(columns=("wind",), lags=(1,))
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
    assert generated["wind_lag_1"].to_list() == [10.0, None, 100.0, None]


@pytest.mark.parametrize("lags", [(), (0,), (-1,), (True,), (1, 1)])
def test_lag_features_reject_invalid_lags(lags):
    with pytest.raises(ValueError):
        LagFeatures(columns=("wind",), lags=lags)


def test_lag_features_require_at_least_one_column():
    with pytest.raises(ValueError, match="at least one column"):
        LagFeatures(columns=(), lags=(1,))
