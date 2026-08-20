import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Protocol, runtime_checkable

import polars as pl

from .types import DataSchema


def _finite_number(value: Real, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} must be a real number.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} must be finite.")
    return normalized


def _binary_label(condition: pl.Expr) -> pl.Expr:
    return (
        pl.when(condition)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
    )


@runtime_checkable
class ThresholdStrategy(Protocol):
    """Calculate a scalar threshold from a source column."""

    def expression(self, source_column: str) -> pl.Expr:
        """Return a literal or aggregate threshold expression."""
        ...


@dataclass(frozen=True, slots=True)
class MeanThreshold:
    def expression(self, source_column: str) -> pl.Expr:
        return pl.col(source_column).mean()


@dataclass(frozen=True, slots=True)
class MedianThreshold:
    def expression(self, source_column: str) -> pl.Expr:
        return pl.col(source_column).median()


@dataclass(frozen=True, slots=True)
class QuantileThreshold:
    quantile: float

    def __post_init__(self) -> None:
        quantile = _finite_number(self.quantile, "quantile")
        if not 0.0 <= quantile <= 1.0:
            raise ValueError("quantile must be between 0 and 1.")
        object.__setattr__(self, "quantile", quantile)

    def expression(self, source_column: str) -> pl.Expr:
        return pl.col(source_column).quantile(
            self.quantile,
            interpolation="linear",
        )


@dataclass(frozen=True, slots=True)
class FixedThreshold:
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _finite_number(self.value, "value"))

    def expression(self, source_column: str) -> pl.Expr:
        return pl.lit(self.value)


@dataclass(frozen=True, slots=True)
class BinaryTarget:
    """Label values strictly above the configured threshold as positive."""

    threshold: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "threshold",
            _finite_number(self.threshold, "threshold"),
        )

    def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (schema.target_source,)

    def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (schema.target,)

    def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
        target = _binary_label(pl.col(schema.target_source) > self.threshold)
        return (target.alias(schema.target),)


@dataclass(frozen=True, slots=True)
class TernaryTarget:
    """Label values below, inside, or above an inclusive neutral interval."""

    lower_threshold: float = -0.01
    upper_threshold: float = 0.01

    def __post_init__(self) -> None:
        lower = _finite_number(self.lower_threshold, "lower_threshold")
        upper = _finite_number(self.upper_threshold, "upper_threshold")
        if lower >= upper:
            raise ValueError("lower_threshold must be less than upper_threshold.")
        object.__setattr__(self, "lower_threshold", lower)
        object.__setattr__(self, "upper_threshold", upper)

    def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (schema.target_source,)

    def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (schema.target,)

    def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
        source = pl.col(schema.target_source)
        target = (
            pl.when(source > self.upper_threshold)
            .then(pl.lit(1, dtype=pl.Int8))
            .when(source < self.lower_threshold)
            .then(pl.lit(-1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
        )
        return (target.alias(schema.target),)


@dataclass(frozen=True, slots=True)
class ChainTarget:
    """Create activation and direction labels for a two-stage classifier."""

    activation_threshold: ThresholdStrategy = field(default_factory=MeanThreshold)
    direction_threshold: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.activation_threshold, ThresholdStrategy):
            raise TypeError(
                "activation_threshold must implement ThresholdStrategy."
            )
        object.__setattr__(
            self,
            "direction_threshold",
            _finite_number(self.direction_threshold, "direction_threshold"),
        )

    def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (schema.target_source,)

    def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
        return (f"{schema.target}_1", f"{schema.target}_2")

    def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
        source = pl.col(schema.target_source)
        activation = _binary_label(
            source > self.activation_threshold.expression(schema.target_source)
        )
        direction = _binary_label(source > self.direction_threshold)
        first_stage, second_stage = self.output_columns(schema)
        return (
            activation.alias(first_stage),
            direction.alias(second_stage),
        )
