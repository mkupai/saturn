import datetime

import numpy as np
import polars as pl
import pytest

from saturn.preprocessing import DataSchema, RollingFeatures


def test_rolling_features_calculate_each_configured_statistic():
    timestamps = [
        datetime.datetime(2024, 1, day, tzinfo=datetime.UTC) for day in range(1, 8)
    ]
    values = [1.0, 4.0, 2.0, 8.0, 5.0, 9.0, 3.0]
    schema = DataSchema(base_features=("wind",))
    generator = RollingFeatures(columns=["wind"], windows=[3, 4])
    generated = (
        pl.DataFrame(
            {
                "date": timestamps,
                "wind": values,
                "spread": [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            }
        )
        .lazy()
        .with_columns(generator.expressions(schema))
        .drop_nulls(subset=generator.output_columns(schema))
        .collect()
    )

    # Windows end at the previous row, e.g. the first complete row (index 4)
    # uses values[1:4] for window 3 and values[0:4] for window 4.
    expected = {
        "wind_rolling_mean_3": [14 / 3, 5.0, 22 / 3],
        "wind_rolling_std_3": np.sqrt([28 / 3, 9.0, 13 / 3]),
        "wind_rolling_min_3": [2.0, 2.0, 5.0],
        "wind_rolling_max_3": [8.0, 8.0, 9.0],
        "wind_rolling_median_3": [4.0, 5.0, 8.0],
        "wind_rolling_mean_4": [3.75, 4.75, 6.0],
        "wind_rolling_std_4": np.sqrt([115 / 12, 6.25, 10.0]),
        "wind_rolling_min_4": [1.0, 2.0, 2.0],
        "wind_rolling_max_4": [8.0, 8.0, 9.0],
        "wind_rolling_median_4": [3.0, 4.5, 6.5],
    }
    for name, values in expected.items():
        np.testing.assert_allclose(generated[name].to_numpy(), values)


def test_rolling_features_require_a_complete_window_of_past_rows():
    schema = DataSchema(base_features=("wind",))
    generator = RollingFeatures(columns=("wind",), windows=(3,))
    generated = (
        pl.DataFrame(
            {
                "date": [datetime.datetime(2024, 1, day) for day in range(1, 5)],
                "wind": [1.0, 2.0, 3.0, 4.0],
            }
        )
        .lazy()
        .with_columns(generator.expressions(schema))
        .collect()
    )

    for name in generator.output_columns(schema):
        assert generated[name].null_count() == 3
    assert generated["wind_rolling_mean_3"].to_list() == [None, None, None, 2.0]
    assert generated["wind_rolling_std_3"].to_list() == [None, None, None, 1.0]


def test_rolling_features_never_use_the_current_or_future_rows():
    schema = DataSchema()
    generator = RollingFeatures(columns=("spread",), windows=(2, 3))
    frame = pl.DataFrame(
        {
            "date": [datetime.datetime(2024, 1, day) for day in range(1, 7)],
            "spread": [1.0, -2.0, 3.0, -4.0, 5.0, -6.0],
        }
    )
    changed = frame.with_columns(
        pl.when(pl.col("date") >= datetime.datetime(2024, 1, 5))
        .then(pl.col("spread") * 100)
        .otherwise(pl.col("spread"))
    )

    def features(data):
        return data.with_columns(generator.expressions(schema)).select(
            generator.output_columns(schema)
        )

    # Changing the values on and after Jan 5 must not change the features of
    # Jan 5 (row 4) or any earlier row.
    assert features(frame)[:5].equals(features(changed)[:5])
    assert not features(frame)[5:].equals(features(changed)[5:])


def test_rolling_features_are_time_ordered_and_partitioned_by_entity():
    schema = DataSchema(
        base_features=("wind",),
        group_columns=("market",),
    )
    generator = RollingFeatures(
        columns=("wind",),
        windows=(2,),
        statistics=("mean",),
    )
    source = pl.DataFrame(
        {
            "date": [
                datetime.datetime(2024, 1, 3),
                datetime.datetime(2024, 1, 1),
                datetime.datetime(2024, 1, 2),
                datetime.datetime(2024, 1, 3),
                datetime.datetime(2024, 1, 1),
                datetime.datetime(2024, 1, 2),
            ],
            "market": ["A", "A", "A", "B", "B", "B"],
            "wind": [30.0, 10.0, 20.0, 300.0, 100.0, 200.0],
        }
    )

    generated = source.lazy().with_columns(generator.expressions(schema)).collect()

    assert generator.required_columns(schema) == ("date", "market", "wind")
    # Jan 3 averages Jan 1 and Jan 2 of the same market only.
    assert generated["wind_rolling_mean_2"].to_list() == [
        15.0,
        None,
        None,
        150.0,
        None,
        None,
    ]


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
