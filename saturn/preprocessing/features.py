import datetime
import math
from dataclasses import dataclass

import polars as pl

from .types import DataSchema, _duplicates, _normalize_names


def _over_time(expression: pl.Expr, schema: DataSchema) -> pl.Expr:
    if schema.group_columns:
        return expression.over(
            partition_by=schema.group_columns,
            order_by=schema.timestamp,
        )
    return expression.over(order_by=schema.timestamp)


@dataclass(frozen=True, slots=True)
class CalendarFeatures:
    """Extract calendar values and holiday flags from the timestamp column."""

    holidays: tuple[datetime.date, ...] = ()

    def __post_init__(self) -> None:
        normalized: list[datetime.date] = []
        for value in self.holidays:
            if isinstance(value, datetime.datetime):
                value = value.date()
            if not isinstance(value, datetime.date):
                raise TypeError("holidays must contain date or datetime values.")
            if value not in normalized:
                normalized.append(value)
        object.__setattr__(self, "holidays", tuple(normalized))

    def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (schema.timestamp,)

    def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (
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
        )

    def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
        timestamp = pl.col(schema.timestamp)
        if self.holidays:
            is_holiday = timestamp.dt.date().is_in(self.holidays).cast(pl.Int8)
        else:
            is_holiday = pl.lit(0, dtype=pl.Int8)

        return (
            timestamp.dt.hour().alias("hour"),
            timestamp.dt.year().alias("year"),
            timestamp.dt.month().alias("month"),
            timestamp.dt.quarter().alias("quarter"),
            (timestamp.dt.weekday() - 1).alias("day_of_week"),
            timestamp.dt.day().alias("day_of_month"),
            timestamp.dt.ordinal_day().alias("day_of_year"),
            timestamp.dt.week().alias("week_of_year"),
            (timestamp.dt.weekday() >= 6).cast(pl.Int8).alias("is_weekend"),
            is_holiday.alias("is_holiday"),
        )


@dataclass(frozen=True, slots=True)
class CyclicalTimeFeatures:
    """Encode calendar cycles directly from the timestamp column."""

    def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (schema.timestamp,)

    def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (
            "sin_hour",
            "cos_hour",
            "sin_day",
            "cos_day",
            "sin_month",
            "cos_month",
            "sin_quarter",
            "cos_quarter",
        )

    def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
        timestamp = pl.col(schema.timestamp)
        cycles = (
            ("hour", timestamp.dt.hour(), 24),
            ("day", timestamp.dt.ordinal_day(), 365),
            ("month", timestamp.dt.month(), 12),
            ("quarter", timestamp.dt.quarter(), 4),
        )

        expressions: list[pl.Expr] = []
        for name, values, period in cycles:
            angle = values.cast(pl.Float64) * (math.tau / period)
            expressions.extend(
                (
                    angle.sin().alias(f"sin_{name}"),
                    angle.cos().alias(f"cos_{name}"),
                )
            )
        return tuple(expressions)


@dataclass(frozen=True, slots=True)
class LagFeatures:
    """Create time-ordered lag expressions, optionally partitioned by entity."""

    columns: tuple[str, ...]
    lags: tuple[int, ...]

    def __post_init__(self) -> None:
        columns = _normalize_names(self.columns, "columns")
        if not columns:
            raise ValueError("columns must contain at least one column name.")

        lags = tuple(self.lags)
        invalid = [
            lag
            for lag in lags
            if isinstance(lag, bool) or not isinstance(lag, int) or lag <= 0
        ]
        if invalid:
            raise ValueError(f"lags must contain positive integers: {invalid!r}.")
        if not lags:
            raise ValueError("lags must contain at least one value.")
        duplicates = _duplicates(lags)
        if duplicates:
            raise ValueError(f"lags contains duplicate values: {duplicates!r}.")

        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "lags", lags)

    def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys((schema.timestamp, *schema.group_columns, *self.columns))
        )

    def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return tuple(
            f"{column}_lag_{lag}" for column in self.columns for lag in self.lags
        )

    def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
        expressions: list[pl.Expr] = []
        for column in self.columns:
            for lag in self.lags:
                shifted = _over_time(pl.col(column).shift(lag), schema)
                expressions.append(shifted.alias(f"{column}_lag_{lag}"))
        return tuple(expressions)


@dataclass(frozen=True, slots=True)
class RollingFeatures:
    """Create row-based rolling statistics ordered by timestamp.

    Each window covers the ``window`` rows *before* the current row, so the
    current value never contributes to its own feature. This keeps rolling
    statistics of the target source free of label leakage.
    """

    columns: tuple[str, ...]
    windows: tuple[int, ...]
    statistics: tuple[str, ...] = ("mean", "std", "min", "max", "median")

    def __post_init__(self) -> None:
        columns = _normalize_names(self.columns, "columns")
        if not columns:
            raise ValueError("columns must contain at least one column name.")

        windows = tuple(self.windows)
        invalid_windows = [
            window
            for window in windows
            if isinstance(window, bool) or not isinstance(window, int) or window <= 0
        ]
        if invalid_windows:
            raise ValueError(
                f"windows must contain positive integers: {invalid_windows!r}."
            )
        if not windows:
            raise ValueError("windows must contain at least one value.")
        duplicate_windows = _duplicates(windows)
        if duplicate_windows:
            raise ValueError(
                f"windows contains duplicate values: {duplicate_windows!r}."
            )

        statistics = _normalize_names(self.statistics, "statistics")
        if not statistics:
            raise ValueError("statistics must contain at least one value.")
        supported = {"mean", "std", "min", "max", "median"}
        unsupported = [name for name in statistics if name not in supported]
        if unsupported:
            raise ValueError(f"Unsupported rolling statistics: {unsupported!r}.")

        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "statistics", statistics)

    def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys((schema.timestamp, *schema.group_columns, *self.columns))
        )

    def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return tuple(
            f"{column}_rolling_{statistic}_{window}"
            for column in self.columns
            for window in self.windows
            for statistic in self.statistics
        )

    def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
        expressions: list[pl.Expr] = []
        for column in self.columns:
            for window in self.windows:
                values = pl.col(column).shift(1)
                rolling = {
                    "mean": values.rolling_mean(window, min_samples=window),
                    "std": values.rolling_std(window, min_samples=window, ddof=1),
                    "min": values.rolling_min(window, min_samples=window),
                    "max": values.rolling_max(window, min_samples=window),
                    "median": values.rolling_median(window, min_samples=window),
                }
                for statistic in self.statistics:
                    name = f"{column}_rolling_{statistic}_{window}"
                    expressions.append(
                        _over_time(rolling[statistic], schema).alias(name)
                    )
        return tuple(expressions)
