from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from .types import DataSchema


def _tuple(values):
    if isinstance(values, (str, bytes)):
        raise TypeError("Configuration lists must not be strings.")
    return tuple(values)


def _section(values: Mapping[str, Any], name: str) -> dict[str, Any]:
    section = values.get(name, {})
    if not isinstance(section, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    return dict(section)


@dataclass(frozen=True, slots=True)
class FeaturesConfig:
    """Settings for feature generators; column names live in DataSchema."""

    calendar: bool = True
    holiday_country: str | None = "DE"
    cyclical: bool = False
    rolling_windows: tuple[int, ...] = (3, 6, 12, 24, 48, 96)
    rolling_statistics: tuple[str, ...] = ("mean", "std", "min", "max", "median")
    lags: tuple[int, ...] = (1, 2, 3, 6, 12, 24, 48, 96)

    def __post_init__(self) -> None:
        if not isinstance(self.calendar, bool) or not isinstance(self.cyclical, bool):
            raise TypeError("calendar and cyclical must be booleans.")
        if self.holiday_country is not None and (
            not isinstance(self.holiday_country, str) or not self.holiday_country
        ):
            raise ValueError("holiday_country must be a non-empty string or null.")
        object.__setattr__(self, "rolling_windows", _tuple(self.rolling_windows))
        object.__setattr__(
            self,
            "rolling_statistics",
            _tuple(self.rolling_statistics),
        )
        object.__setattr__(self, "lags", _tuple(self.lags))


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str = "lightgbm"
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("model.name must be a non-empty string.")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("model.parameters must be a mapping.")
        object.__setattr__(self, "parameters", dict(self.parameters))


@dataclass(frozen=True, slots=True)
class TargetConfig:
    name: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise ValueError("target.name must be a non-empty string or null.")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("target.parameters must be a mapping.")
        object.__setattr__(self, "parameters", dict(self.parameters))


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    n_splits: int = 365
    test_size: int = 96
    embargo: int = 0

    def __post_init__(self) -> None:
        for name, value in (("n_splits", self.n_splits), ("test_size", self.test_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"training.{name} must be a positive integer.")
        if (
            isinstance(self.embargo, bool)
            or not isinstance(self.embargo, int)
            or self.embargo < 0
        ):
            raise ValueError("training.embargo must be a non-negative integer.")


@dataclass(frozen=True, slots=True)
class RunConfig:
    data_path: Path = Path("data/data.csv")
    timezone: str = "UTC"
    schema: DataSchema = field(default_factory=DataSchema)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_path", Path(self.data_path))

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "RunConfig":
        """Build a validated config from a parsed YAML mapping."""
        if not isinstance(values, Mapping):
            raise TypeError("Configuration must be a mapping.")

        allowed = {
            "data_path",
            "timezone",
            "schema",
            "features",
            "model",
            "target",
            "training",
        }
        unknown = set(values).difference(allowed)
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)!r}.")

        return cls(
            data_path=values.get("data_path", "data/data.csv"),
            timezone=values.get("timezone", "UTC"),
            schema=DataSchema(**_section(values, "schema")),
            features=FeaturesConfig(**_section(values, "features")),
            model=ModelConfig(**_section(values, "model")),
            target=TargetConfig(**_section(values, "target")),
            training=TrainingConfig(**_section(values, "training")),
        )


def load_config(path: str | Path) -> RunConfig:
    """Load a run config, resolving its data path relative to the YAML file."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as file:
        values = yaml.safe_load(file) or {}

    config = RunConfig.from_mapping(values)
    if config.data_path.is_absolute():
        return config
    return replace(config, data_path=config_path.parent / config.data_path)


__all__ = [
    "FeaturesConfig",
    "ModelConfig",
    "RunConfig",
    "TargetConfig",
    "TrainingConfig",
    "load_config",
]
