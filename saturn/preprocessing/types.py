from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, Self, TypeVar, runtime_checkable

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
        raise TypeError(f"{field_name} must be a sequence of column names, not a string.")

    normalized = tuple(names)
    invalid = [name for name in normalized if not isinstance(name, str) or not name]
    if invalid:
        raise ValueError(f"{field_name} contains invalid column names: {invalid!r}.")

    duplicates = _duplicates(normalized)
    if duplicates:
        raise ValueError(f"{field_name} contains duplicate column names: {duplicates!r}.")

    return normalized


def _unique(names: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(names))


@dataclass(frozen=True, slots=True)
class DataSchema:
    """Column roles expected by the preprocessing pipeline."""

    timestamp: str = "date"
    target_source: str = "spread"
    target: str = "target"
    metadata: tuple[str, ...] | None = None
    base_features: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        roles = (self.timestamp, self.target_source, self.target)
        invalid_roles = [name for name in roles if not isinstance(name, str) or not name]
        if invalid_roles:
            raise ValueError(f"Column roles must be non-empty strings: {invalid_roles!r}.")
        if len(set(roles)) != len(roles):
            raise ValueError("timestamp, target_source, and target must use distinct columns.")

        metadata = self.metadata
        if metadata is None:
            metadata = (self.timestamp, self.target_source)

        object.__setattr__(self, "metadata", _normalize_names(metadata, "metadata"))
        object.__setattr__(
            self,
            "base_features",
            _normalize_names(self.base_features, "base_features"),
        )
        object.__setattr__(self, "entities", _normalize_names(self.entities, "entities"))

        protected = set(self.protected_columns)
        overlap = [name for name in self.base_features if name in protected]
        if overlap:
            raise ValueError(
                "base_features cannot contain protected columns: "
                f"{overlap!r}."
            )

    @property
    def metadata_columns(self) -> tuple[str, ...]:
        assert self.metadata is not None
        return self.metadata

    @property
    def protected_columns(self) -> tuple[str, ...]:
        return _unique(
            (
                self.timestamp,
                self.target_source,
                self.target,
                *self.metadata_columns,
                *self.entities,
            )
        )

    @property
    def required_input_columns(self) -> tuple[str, ...]:
        return _unique(
            (
                self.timestamp,
                self.target_source,
                *self.metadata_columns,
                *self.entities,
                *self.base_features,
            )
        )

    def validate_columns(self, columns: Iterable[str]) -> None:
        available = tuple(columns)
        duplicates = _duplicates(available)
        if duplicates:
            raise ValueError(f"Input contains duplicate columns: {duplicates!r}.")

        missing = [name for name in self.required_input_columns if name not in available]
        if missing:
            raise ValueError(
                "Missing required columns: "
                f"{missing!r}. Available columns: {list(available)!r}."
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "target_source": self.target_source,
            "target": self.target,
            "metadata": list(self.metadata_columns),
            "base_features": list(self.base_features),
            "entities": list(self.entities),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> Self:
        return cls(**values)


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

        feature_names = _normalize_names(self.feature_names, "feature_names")
        object.__setattr__(self, "feature_names", feature_names)
        if self.features.shape[1] != len(feature_names):
            raise ValueError(
                "feature_names must contain one name for each feature column."
            )

        row_count = self.features.shape[0]
        if self.target.shape[0] != row_count:
            raise ValueError("features and target must have the same number of rows.")
        if self.metadata.height != row_count:
            raise ValueError("features and metadata must have the same number of rows.")

    def as_tuple(self) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
        return self.features, self.target, self.metadata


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
