"""Turn raw columns into model features and a label.

Each add_* function takes a Polars DataFrame and returns it with new
columns. Lags and rolling windows are computed in time order within each
group, whatever the row order. build_dataset puts it all together.
"""

import math

import holidays
import polars as pl
import polars.selectors as cs

CALENDAR_COLUMNS = [
    "hour",
    "year",
    "month",
    "quarter",
    "day_of_week",
    "day_of_month",
    "day_of_year",
    "week_of_year",
    "is_weekend",
    "is_holiday",
]
CYCLES = {"hour": 24, "day": 365, "month": 12, "quarter": 4}
ROLLING_STATISTICS = ["mean", "std", "min", "max", "median"]


def _per_group_in_time_order(expression, timestamp, group_columns):
    if group_columns:
        return expression.over(partition_by=group_columns, order_by=timestamp)
    return expression.over(order_by=timestamp)


def add_calendar(data, columns, timestamp, holiday_country=None):
    """Add the chosen calendar columns, named as in CALENDAR_COLUMNS.

    is_holiday is 1 on the public holidays of holiday_country, else 0.
    """
    ts = pl.col(timestamp)
    is_holiday = pl.lit(0, dtype=pl.Int8)
    if holiday_country and "is_holiday" in columns:
        years = data[timestamp].dt.year()
        dates = holidays.country_holidays(
            holiday_country, years=range(years.min(), years.max() + 1)
        )
        is_holiday = ts.dt.date().is_in(list(dates)).cast(pl.Int8)

    values = {
        "hour": ts.dt.hour(),
        "year": ts.dt.year(),
        "month": ts.dt.month(),
        "quarter": ts.dt.quarter(),
        "day_of_week": ts.dt.weekday() - 1,  # Monday = 0
        "day_of_month": ts.dt.day(),
        "day_of_year": ts.dt.ordinal_day(),
        "week_of_year": ts.dt.week(),
        "is_weekend": (ts.dt.weekday() >= 6).cast(pl.Int8),
        "is_holiday": is_holiday,
    }
    return data.with_columns([values[name].alias(name) for name in columns])


def add_cyclical(data, timestamp):
    """Add sin/cos encodings of hour, day of year, month and quarter."""
    ts = pl.col(timestamp)
    values = {
        "hour": ts.dt.hour(),
        "day": ts.dt.ordinal_day(),
        "month": ts.dt.month(),
        "quarter": ts.dt.quarter(),
    }
    columns = []
    for name, period in CYCLES.items():
        angle = values[name].cast(pl.Float64) * (math.tau / period)
        columns += [angle.sin().alias(f"sin_{name}"), angle.cos().alias(f"cos_{name}")]
    return data.with_columns(columns)


def cyclical_columns():
    return [f"{trig}_{name}" for name in CYCLES for trig in ("sin", "cos")]


def add_lags(data, columns, lags, timestamp, group_columns=()):
    """Add `<column>_lag_<n>`: the value n rows earlier in the same group."""
    return data.with_columns(
        [
            _per_group_in_time_order(
                pl.col(column).shift(lag), timestamp, group_columns
            ).alias(f"{column}_lag_{lag}")
            for column in columns
            for lag in lags
        ]
    )


def add_rolling(data, columns, windows, statistics, timestamp, group_columns=()):
    """Add `<column>_rolling_<statistic>_<window>` over the previous rows.

    The window ends at the row before the current one, so the current value
    never feeds its own feature (no leakage, even for the target source).
    """
    new_columns = []
    for column in columns:
        past_values = pl.col(column).shift(1)
        for window in windows:
            for statistic in statistics:
                if statistic not in ROLLING_STATISTICS:
                    raise ValueError(
                        f"Unknown rolling statistic {statistic!r}; "
                        f"use one of {ROLLING_STATISTICS}."
                    )
                # e.g. past_values.rolling_mean(window, min_samples=window)
                rolling = getattr(past_values, f"rolling_{statistic}")
                expression = rolling(window, min_samples=window)
                new_columns.append(
                    _per_group_in_time_order(
                        expression, timestamp, group_columns
                    ).alias(f"{column}_rolling_{statistic}_{window}")
                )
    return data.with_columns(new_columns)


def add_target(
    data,
    source,
    name,
    kind="binary",
    threshold=0.0,
    lower_threshold=-0.01,
    upper_threshold=0.01,
    horizon=0,
    timestamp=None,
    group_columns=(),
):
    """Add the label column `name`, made from the `source` column.

    binary:  1 if source > threshold, else 0.
    ternary: 1 above upper_threshold, -1 below lower_threshold, else 0.

    With a horizon, the label is about the change instead: source `horizon`
    rows later minus source now, within each group. The last `horizon` rows
    of a group have no future value, so their label is empty.
    """
    value = pl.col(source)
    if horizon:
        future = _per_group_in_time_order(
            value.shift(-horizon), timestamp, group_columns
        )
        value = future - value
    if kind == "binary":
        label = (value > threshold).cast(pl.Int8)
    elif kind == "ternary":
        label = (
            pl.when(value > upper_threshold)
            .then(1)
            .when(value < lower_threshold)
            .then(-1)
            .when(value.is_not_null())
            .then(0)
            .cast(pl.Int8)
        )
    else:
        raise ValueError(f"Unknown target {kind!r}; use binary or ternary.")
    return data.with_columns(label.alias(name))


def build_dataset(data, config):
    """Add all configured features and the label, then clean up.

    Returns the dataset and the list of feature column names. The dataset
    keeps only the columns needed later, drops rows with a missing value
    (for example the first rows of a lag), and is sorted by time.
    """
    schema, settings = config.schema, config.features
    # Without a horizon the current value decides the label, so it cannot be a feature.
    if not config.target.horizon and schema.target_source in schema.base_features:
        raise ValueError(
            f"{schema.target_source!r} is the target source and cannot be a base "
            "feature: its current value decides the label. Use lag_columns."
        )

    feature_names = list(schema.base_features)
    if settings.calendar:
        data = add_calendar(
            data, settings.calendar, schema.timestamp, settings.holiday_country
        )
        feature_names += settings.calendar
    if settings.cyclical:
        data = add_cyclical(data, schema.timestamp)
        feature_names += cyclical_columns()
    if schema.rolling_columns:
        data = add_rolling(
            data,
            schema.rolling_columns,
            settings.rolling_windows,
            settings.rolling_statistics,
            schema.timestamp,
            schema.group_columns,
        )
        feature_names += [
            f"{column}_rolling_{statistic}_{window}"
            for column in schema.rolling_columns
            for window in settings.rolling_windows
            for statistic in settings.rolling_statistics
        ]
    if schema.lag_columns:
        data = add_lags(
            data,
            schema.lag_columns,
            settings.lags,
            schema.timestamp,
            schema.group_columns,
        )
        feature_names += [
            f"{column}_lag_{lag}"
            for column in schema.lag_columns
            for lag in settings.lags
        ]
    data = add_target(
        data,
        schema.target_source,
        schema.target,
        config.target.name,
        horizon=config.target.horizon,
        timestamp=schema.timestamp,
        group_columns=schema.group_columns,
        **config.target.parameters,
    )

    columns = [
        schema.timestamp,
        *schema.group_columns,
        schema.target_source,
        schema.target,
        *feature_names,
    ]
    columns = list(dict.fromkeys(columns))  # the source may also be a feature
    data = (
        data.select(columns)
        .drop_nulls()
        .drop_nans(subset=cs.float())
        .sort([schema.timestamp, *schema.group_columns], maintain_order=True)
    )
    return data, feature_names
