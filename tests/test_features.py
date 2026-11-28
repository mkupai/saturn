import datetime

import numpy as np
import polars as pl
import pytest

from saturn.config import Config, Features, Schema, Target
from saturn.features import (
    CALENDAR_COLUMNS,
    add_calendar,
    add_cyclical,
    add_lags,
    add_rolling,
    add_target,
    build_dataset,
)


def days(count, start=datetime.datetime(2024, 1, 1)):
    return [start + datetime.timedelta(days=day) for day in range(count)]


def test_calendar_columns_and_holidays():
    timestamps = [
        datetime.datetime(2024, 1, 1, 0, tzinfo=datetime.UTC),  # New Year, Monday
        datetime.datetime(2024, 1, 6, 12, tzinfo=datetime.UTC),  # Saturday
        datetime.datetime(2024, 4, 1, 12, tzinfo=datetime.UTC),  # Easter Monday
        datetime.datetime(2024, 12, 31, 23, tzinfo=datetime.UTC),
    ]

    data = add_calendar(
        pl.DataFrame({"date": timestamps}), CALENDAR_COLUMNS, "date", "DE"
    )

    assert data.select(CALENDAR_COLUMNS).to_dict(as_series=False) == {
        "hour": [0, 12, 12, 23],
        "year": [2024, 2024, 2024, 2024],
        "month": [1, 1, 4, 12],
        "quarter": [1, 1, 2, 4],
        "day_of_week": [0, 5, 0, 1],
        "day_of_month": [1, 6, 1, 31],
        "day_of_year": [1, 6, 92, 366],
        "week_of_year": [1, 1, 14, 1],
        "is_weekend": [0, 1, 0, 0],
        "is_holiday": [1, 0, 1, 0],
    }


def test_no_holiday_country_means_no_holidays():
    data = add_calendar(pl.DataFrame({"date": days(1)}), ["is_holiday"], "date")

    assert data["is_holiday"].to_list() == [0]


def test_calendar_adds_only_the_chosen_columns():
    data = add_calendar(pl.DataFrame({"date": days(2)}), ["hour", "is_weekend"], "date")

    assert data.columns == ["date", "hour", "is_weekend"]


def test_cyclical_columns():
    data = add_cyclical(
        pl.DataFrame({"date": [datetime.datetime(2024, 1, 1, 6)]}), "date"
    )

    assert data["sin_hour"].item() == pytest.approx(1.0)
    assert data["cos_hour"].item() == pytest.approx(0.0, abs=1e-12)
    assert data["sin_month"].item() == pytest.approx(np.sin(2 * np.pi / 12))


def test_lags_shift_by_rows_within_each_group_in_time_order():
    data = pl.DataFrame(
        {
            "date": days(3)[::-1] * 2,  # newest first: row order must not matter
            "market": ["A"] * 3 + ["B"] * 3,
            "wind": [3.0, 2.0, 1.0, 30.0, 20.0, 10.0],
        }
    )

    lagged = add_lags(data, ["wind"], [1, 2], "date", ["market"])

    assert lagged["wind_lag_1"].to_list() == [2.0, 1.0, None, 20.0, 10.0, None]
    assert lagged["wind_lag_2"].to_list() == [1.0, None, None, 10.0, None, None]


def test_rolling_statistics_use_only_past_rows():
    data = pl.DataFrame({"date": days(7), "wind": [1.0, 4.0, 2.0, 8.0, 5.0, 9.0, 3.0]})

    rolled = add_rolling(
        data, ["wind"], [3], ["mean", "std", "min", "max", "median"], "date"
    )

    # Row 3 (value 8) uses rows 0-2: 1, 4, 2.
    row = rolled.row(3, named=True)
    assert row["wind_rolling_mean_3"] == pytest.approx(7 / 3)
    assert row["wind_rolling_std_3"] == pytest.approx(np.std([1, 4, 2], ddof=1))
    assert row["wind_rolling_min_3"] == 1.0
    assert row["wind_rolling_max_3"] == 4.0
    assert row["wind_rolling_median_3"] == 2.0
    assert rolled["wind_rolling_mean_3"][:3].null_count() == 3


def test_rolling_features_never_see_the_current_or_future_values():
    data = pl.DataFrame({"date": days(6), "spread": [1.0, -2.0, 3.0, -4.0, 5.0, -6.0]})
    changed = data.with_columns(
        pl.when(pl.col("date") >= datetime.datetime(2024, 1, 5))
        .then(pl.col("spread") * 100)
        .otherwise(pl.col("spread"))
    )

    def features(frame):
        rolled = add_rolling(frame, ["spread"], [2, 3], ["mean", "max"], "date")
        return rolled.drop("date", "spread")

    # Changing Jan 5 onward must leave the features of Jan 5 and before alone.
    assert features(data)[:5].equals(features(changed)[:5])
    assert not features(data)[5:].equals(features(changed)[5:])


def test_rolling_is_computed_per_group():
    data = pl.DataFrame(
        {
            "date": days(3) * 2,
            "market": ["A"] * 3 + ["B"] * 3,
            "wind": [10.0, 20.0, 30.0, 100.0, 200.0, 300.0],
        }
    )

    rolled = add_rolling(data, ["wind"], [2], ["mean"], "date", ["market"])

    assert rolled["wind_rolling_mean_2"].to_list() == [
        None,
        None,
        15.0,
        None,
        None,
        150.0,
    ]


def test_unknown_rolling_statistic_is_rejected():
    with pytest.raises(ValueError, match="variance"):
        add_rolling(
            pl.DataFrame({"date": days(1), "x": [1.0]}),
            ["x"],
            [2],
            ["variance"],
            "date",
        )


def test_binary_and_ternary_targets():
    data = pl.DataFrame({"spread": [-0.02, -0.01, 0.0, 0.01, 0.02]})

    binary = add_target(data, "spread", "target")
    ternary = add_target(data, "spread", "target", "ternary")

    assert binary["target"].to_list() == [0, 0, 0, 1, 1]
    assert ternary["target"].to_list() == [-1, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="Unknown target"):
        add_target(data, "spread", "target", "quaternary")


def test_build_dataset_adds_features_drops_incomplete_rows_and_sorts():
    raw = pl.DataFrame(
        {
            "date": days(5)[::-1],
            "wind": [5.0, 4.0, 3.0, 2.0, 1.0],
            "spread": [1.0, -1.0, 1.0, -1.0, 1.0],
        }
    )
    config = Config(
        schema=Schema(base_features=["wind"], lag_columns=["wind"]),
        features=Features(lags=[1]),
    )

    data, feature_names = build_dataset(raw, config)

    assert feature_names == ["wind", "wind_lag_1"]
    assert data["date"].to_list() == days(5)[1:]  # first row has no lag
    assert data["wind_lag_1"].to_list() == [1.0, 2.0, 3.0, 4.0]
    assert data["target"].to_list() == [0, 1, 0, 1]


def test_build_dataset_passes_target_parameters():
    raw = pl.DataFrame(
        {"date": days(3), "wind": [1.0, 2.0, 3.0], "spread": [-1.0, 0.0, 1.0]}
    )
    config = Config(
        schema=Schema(base_features=["wind"]),
        features=Features(),
        target=Target(
            name="ternary", parameters={"lower_threshold": -0.5, "upper_threshold": 0.5}
        ),
    )

    data, _ = build_dataset(raw, config)

    assert data["target"].to_list() == [-1, 0, 1]


def test_target_source_cannot_be_a_base_feature():
    config = Config(schema=Schema(base_features=["spread"]))

    with pytest.raises(ValueError, match="lag_columns"):
        build_dataset(pl.DataFrame({"date": days(1), "spread": [1.0]}), config)


def test_with_a_horizon_the_label_is_about_the_change():
    data = pl.DataFrame({"date": days(5), "y": [1.0, 3.0, 2.0, 2.0, 5.0]})

    def labels(kind, horizon):
        labelled = add_target(
            data, "y", "target", kind, horizon=horizon, timestamp="date"
        )
        return labelled["target"].to_list()

    assert labels("binary", 1) == [1, 0, 0, 1, None]  # changes +2, -1, 0, +3
    assert labels("binary", 2) == [1, 0, 1, None, None]  # changes +1, -1, +3
    assert labels("ternary", 1) == [1, -1, 0, 1, None]  # flat within +-0.01


def test_horizon_change_is_per_group():
    data = pl.DataFrame(
        {
            "date": [day for day in days(3) for _ in range(2)],
            "group": ["A", "B"] * 3,
            "y": [1.0, 10.0, 2.0, 9.0, 3.0, 8.0],  # A rises, B falls
        }
    )

    labelled = add_target(
        data, "y", "target", horizon=1, timestamp="date", group_columns=["group"]
    )

    assert labelled["target"].to_list() == [1, 0, 1, 0, None, None]


def test_with_a_horizon_the_source_may_be_a_feature():
    raw = pl.DataFrame({"date": days(5), "spread": [1.0, 2.0, 0.0, 4.0, 5.0]})
    config = Config(
        schema=Schema(base_features=["spread"]),
        features=Features(),
        target=Target(horizon=2),
    )

    data, feature_names = build_dataset(raw, config)

    assert feature_names == ["spread"]
    assert data.columns == ["date", "spread", "target"]
    assert data["target"].to_list() == [0, 1, 1]  # 1->0, 2->4, 0->5
