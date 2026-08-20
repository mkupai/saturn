import datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

from saturn.data import DataPreprocessor
from saturn.preprocessing import CalendarFeatures, CyclicalTimeFeatures, DataSchema


def test_polars_calendar_features_match_the_characterized_pandas_output():
    timestamps = [
        datetime.datetime(2024, 1, 1, 0, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 1, 1, 1, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 1, 6, 12, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 4, 1, 12, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 12, 31, 23, 0, tzinfo=datetime.UTC),
    ]
    holidays = [datetime.date(2024, 1, 1)]
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps),
            "wind": [1.0, 2.0, 3.0, 4.0, 5.0],
            "spread": [-1.0, 1.0, -1.0, 1.0, -1.0],
        }
    )
    legacy_features, _, _ = DataPreprocessor(raw, holidays=holidays).preprocess()

    schema = DataSchema(base_features=("wind",))
    calendar = CalendarFeatures(holidays=holidays)
    cyclical = CyclicalTimeFeatures()
    generated = (
        pl.DataFrame({"date": timestamps})
        .lazy()
        .with_columns((*calendar.expressions(schema), *cyclical.expressions(schema)))
        .collect()
    )

    expected_names = (*calendar.output_columns(schema), *cyclical.output_columns(schema))
    assert tuple(generated.columns[1:]) == expected_names
    for name in expected_names:
        np.testing.assert_allclose(
            generated[name].to_numpy(),
            legacy_features[name].to_numpy(),
            atol=1e-12,
        )


def test_cyclical_features_are_independent_of_materialized_calendar_columns():
    schema = DataSchema(
        timestamp="delivery_time",
        target_source="price_delta",
        base_features=("wind",),
    )
    generator = CyclicalTimeFeatures()
    source = pl.DataFrame(
        {
            "delivery_time": [datetime.datetime(2024, 1, 1, 6, 0)],
            "wind": [1.0],
        }
    )

    generated = source.lazy().with_columns(generator.expressions(schema)).collect()

    assert generator.required_columns(schema) == ("delivery_time",)
    assert "hour" not in generated.columns
    assert generated["sin_hour"].item() == pytest.approx(1.0)
    assert generated["cos_hour"].item() == pytest.approx(0.0, abs=1e-12)


def test_calendar_features_normalize_holidays_and_reject_invalid_values():
    generator = CalendarFeatures(
        holidays=[
            datetime.datetime(2024, 1, 1, 12, 0),
            datetime.date(2024, 1, 1),
        ]
    )

    assert generator.holidays == (datetime.date(2024, 1, 1),)
    with pytest.raises(TypeError, match="date or datetime"):
        CalendarFeatures(holidays=["2024-01-01"])
