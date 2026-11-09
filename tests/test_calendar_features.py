import datetime

import numpy as np
import polars as pl
import pytest

from saturn.preprocessing import CalendarFeatures, CyclicalTimeFeatures, DataSchema


def test_calendar_and_cyclical_features_have_expected_values():
    timestamps = [
        datetime.datetime(2024, 1, 1, 0, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 1, 1, 1, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 1, 6, 12, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 4, 1, 12, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 12, 31, 23, 0, tzinfo=datetime.UTC),
    ]
    holidays = [datetime.date(2024, 1, 1)]
    schema = DataSchema(base_features=("wind",))
    calendar = CalendarFeatures(holidays=holidays)
    cyclical = CyclicalTimeFeatures()
    generated = (
        pl.DataFrame({"date": timestamps})
        .lazy()
        .with_columns((*calendar.expressions(schema), *cyclical.expressions(schema)))
        .collect()
    )

    expected_names = (
        *calendar.output_columns(schema),
        *cyclical.output_columns(schema),
    )
    assert tuple(generated.columns[1:]) == expected_names
    assert generated.select(calendar.output_columns(schema)).to_dict(
        as_series=False
    ) == {
        "hour": [0, 1, 12, 12, 23],
        "year": [2024, 2024, 2024, 2024, 2024],
        "month": [1, 1, 1, 4, 12],
        "quarter": [1, 1, 1, 2, 4],
        "day_of_week": [0, 0, 5, 0, 1],
        "day_of_month": [1, 1, 6, 1, 31],
        "day_of_year": [1, 1, 6, 92, 366],
        "week_of_year": [1, 1, 1, 14, 1],
        "is_weekend": [0, 0, 1, 0, 0],
        "is_holiday": [1, 1, 0, 0, 0],
    }
    cycles = {
        "hour": ([0, 1, 12, 12, 23], 24),
        "day": ([1, 1, 6, 92, 366], 365),
        "month": ([1, 1, 1, 4, 12], 12),
        "quarter": ([1, 1, 1, 2, 4], 4),
    }
    for name, (values, period) in cycles.items():
        angles = np.asarray(values) * (2 * np.pi / period)
        np.testing.assert_allclose(
            generated[f"sin_{name}"].to_numpy(),
            np.sin(angles),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            generated[f"cos_{name}"].to_numpy(),
            np.cos(angles),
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
