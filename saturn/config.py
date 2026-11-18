"""Run settings, loaded from a YAML file such as config.yaml.

Each dataclass below mirrors one section of the YAML file. Unknown keys
raise a TypeError, so a typo in the config fails loudly.
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Schema:
    """Which column of the data plays which role."""

    timestamp: str = "date"
    target_source: str = "spread"  # the series the label is made from
    target: str = "target"  # name of the label column that is created
    base_features: list[str] = field(default_factory=list)  # used as they are
    group_columns: list[str] = field(default_factory=list)  # one series per group
    rolling_columns: list[str] = field(default_factory=list)
    lag_columns: list[str] = field(default_factory=list)


@dataclass
class Features:
    calendar: bool = True
    holiday_country: str | None = "DE"
    cyclical: bool = False
    rolling_windows: list[int] = field(default_factory=lambda: [3, 6, 12, 24, 48, 96])
    rolling_statistics: list[str] = field(
        default_factory=lambda: ["mean", "std", "min", "max", "median"]
    )
    lags: list[int] = field(default_factory=lambda: [1, 2, 3, 6, 12, 24, 48, 96])


@dataclass
class Model:
    name: str = "lightgbm"  # lightgbm, xgboost or catboost
    parameters: dict = field(default_factory=dict)  # override the defaults


@dataclass
class Target:
    name: str | None = "binary"  # binary or ternary (None means binary)
    horizon: int = 0  # > 0: label the change over this many rows, not the value
    parameters: dict = field(default_factory=dict)  # thresholds, see add_target


@dataclass
class Training:
    n_splits: int = 365  # number of walk-forward folds
    test_size: int = 96  # timestamps per test fold
    embargo: int = 0  # timestamps left out between train and test
    refit_every: int = 1  # retrain every n folds; 7 with daily folds = weekly


@dataclass
class Config:
    data_path: Path = Path("data/data.csv")
    timezone: str = "UTC"  # zone of timestamps that have no offset
    schema: Schema = field(default_factory=Schema)
    features: Features = field(default_factory=Features)
    model: Model = field(default_factory=Model)
    target: Target = field(default_factory=Target)
    training: Training = field(default_factory=Training)


def load_config(path) -> Config:
    """Read a YAML config. A relative data_path is relative to the YAML file."""
    path = Path(path)
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Config(
        data_path=path.parent / values.pop("data_path", "data/data.csv"),
        timezone=values.pop("timezone", "UTC"),
        schema=Schema(**values.pop("schema", {})),
        features=Features(**values.pop("features", {})),
        model=Model(**values.pop("model", {})),
        target=Target(**values.pop("target", {})),
        training=Training(**values.pop("training", {})),
        **values,  # anything left is an unknown section: Config raises TypeError
    )
