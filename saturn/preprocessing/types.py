from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

import numpy as np
import polars as pl

Value = TypeVar("Value", bound=Hashable)


def _duplicates(values: Sequence[Value]) -> list[Value]:
    seen: set[Value] = set()
    duplicates: list[Value] = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return duplicates


def _normalize_names(names: Sequence[str], field_name: str) -> tuple[str, ...]:
    if isinstance(names, str):
        raise TypeError(
            f"{field_name} must be a sequence of column names, not a string."
        )

    normalized = tuple(names)
    invalid = [name for name in normalized if not isinstance(name, str) or not name]
    if invalid:
        raise ValueError(f"{field_name} contains invalid column names: {invalid!r}.")

    duplicates = _duplicates(normalized)
    if duplicates:
        raise ValueError(
            f"{field_name} contains duplicate column names: {duplicates!r}."
        )

    return normalized


def _unique(names: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(names))


@dataclass(frozen=True, slots=True)
class DataSchema:
    """Column roles expected by the preprocessing pipeline."""

    timestamp: str = "date"
    target_source: str = "spread"
    target: str = "target"
    base_features: tuple[str, ...] = ()
    group_columns: tuple[str, ...] = ()
    rolling_columns: tuple[str, ...] = ()
    lag_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        roles = (self.timestamp, self.target_source, self.target)
        invalid_roles = [
            name for name in roles if not isinstance(name, str) or not name
        ]
        if invalid_roles:
            raise ValueError(
                f"Column roles must be non-empty strings: {invalid_roles!r}."
            )
        if len(set(roles)) != len(roles):
            raise ValueError(
                "timestamp, target_source, and target must use distinct columns."
            )

        object.__setattr__(
            self,
            "base_features",
            _normalize_names(self.base_features, "base_features"),
        )
        object.__setattr__(
            self, "group_columns", _normalize_names(self.group_columns, "group_columns")
        )
        object.__setattr__(
            self,
            "rolling_columns",
            _normalize_names(self.rolling_columns, "rolling_columns"),
        )
        object.__setattr__(
            self,
            "lag_columns",
            _normalize_names(self.lag_columns, "lag_columns"),
        )

        entity_conflicts = [name for name in self.group_columns if name in roles]
        if entity_conflicts:
            raise ValueError(
                f"group_columns cannot contain column roles: {entity_conflicts!r}."
            )

        protected = set(self.protected_columns)
        overlap = [name for name in self.base_features if name in protected]
        if overlap:
            raise ValueError(
                f"base_features cannot contain protected columns: {overlap!r}."
            )

        # The target source may be lagged or rolled (both only use past rows),
        # but the timestamp, the generated target and group columns may not.
        not_derivable = {self.timestamp, self.target, *self.group_columns}
        for field_name in ("rolling_columns", "lag_columns"):
            invalid = [
                name for name in getattr(self, field_name) if name in not_derivable
            ]
            if invalid:
                raise ValueError(
                    f"{field_name} cannot contain timestamp, target or group "
                    f"columns: {invalid!r}."
                )

    @property
    def metadata_columns(self) -> tuple[str, ...]:
        return (self.timestamp, self.target_source, *self.group_columns)

    @property
    def protected_columns(self) -> tuple[str, ...]:
        return (self.timestamp, self.target_source, self.target, *self.group_columns)

    @property
    def required_input_columns(self) -> tuple[str, ...]:
        return _unique(
            (
                *self.metadata_columns,
                *self.base_features,
                *self.rolling_columns,
                *self.lag_columns,
            )
        )


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    """Materialized arrays for training plus named reporting metadata."""

    features: np.ndarray
    target: np.ndarray
    metadata: pl.DataFrame
    feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.features, np.ndarray):
            raise TypeError("features must be a NumPy array.")
        if not isinstance(self.target, np.ndarray):
            raise TypeError("target must be a NumPy array.")
        if not isinstance(self.metadata, pl.DataFrame):
            raise TypeError("metadata must be a Polars DataFrame.")
        if self.features.ndim != 2:
            raise ValueError("features must be a two-dimensional array.")
        if self.target.ndim not in (1, 2):
            raise ValueError("target must be a one- or two-dimensional array.")
        if self.features.shape[1] == 0:
            raise ValueError("features must contain at least one column.")
        if self.target.ndim == 2 and self.target.shape[1] == 0:
            raise ValueError("target must contain at least one column.")

        feature_names = _normalize_names(self.feature_names, "feature_names")
        object.__setattr__(self, "feature_names", feature_names)
        if self.features.shape[1] != len(feature_names):
            raise ValueError(
                "feature_names must contain one name for each feature column."
            )

        row_count = self.features.shape[0]
        if row_count == 0:
            raise ValueError("PreparedDataset must contain at least one row.")
        if self.target.shape[0] != row_count:
            raise ValueError("features and target must have the same number of rows.")
        if self.metadata.height != row_count:
            raise ValueError("features and metadata must have the same number of rows.")


@runtime_checkable
class FeatureGenerator(Protocol):
    """Contract for a component that contributes to one lazy Polars query."""

    def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
        """Return source columns needed by this generator."""
        ...

    def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
        """Return the generated column names in deterministic order."""
        ...

    def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
        """Return named expressions to add to the query plan."""
        ...


@runtime_checkable
class TargetGenerator(Protocol):
    """Contract for a component that creates one or more target columns."""

    def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
        """Return source columns needed to create the target."""
        ...

    def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
        """Return target column names in deterministic order."""
        ...

    def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
        """Return named target expressions to add to the query plan."""
        ...
