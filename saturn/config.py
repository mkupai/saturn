"""Run settings, loaded from a YAML file such as config.yaml.

Each model below mirrors one section of the YAML file. Pydantic checks the
types and allowed values when the file is loaded, and unknown keys are
rejected, so a typo in the config fails loudly before any work starts.
"""

import warnings
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from .features import CALENDAR_COLUMNS, ROLLING_STATISTICS

# BaseModel has an old, deprecated schema() method; our "schema" field replaces it.
warnings.filterwarnings("ignore", message='Field name "schema"', category=UserWarning)

CalendarColumn = Literal[*CALENDAR_COLUMNS]
RollingStatistic = Literal[*ROLLING_STATISTICS]


class Schema(BaseModel):
    """Which column of the data plays which role."""

    model_config = ConfigDict(extra="forbid")  # unknown keys are an error

    timestamp: str = Field(default="date")
    target_source: str = Field(default="spread")  # the series the label is made from
    target: str = Field(default="target")  # name of the label column that is created
    base_features: list[str] = Field(default_factory=list)  # used as they are
    group_columns: list[str] = Field(default_factory=list)  # one series per group
    rolling_columns: list[str] = Field(default_factory=list)
    lag_columns: list[str] = Field(default_factory=list)


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Calendar columns to add, e.g. [hour, day_of_week, is_holiday]; none by default.
    calendar: list[CalendarColumn] = Field(default_factory=list)
    holiday_country: str | None = Field(default="DE")
    cyclical: bool = Field(default=False)
    rolling_windows: list[PositiveInt] = Field(
        default_factory=lambda: [3, 6, 12, 24, 48, 96]
    )
    rolling_statistics: list[RollingStatistic] = Field(
        default_factory=lambda: ["mean", "std", "min", "max", "median"]
    )
    lags: list[PositiveInt] = Field(
        default_factory=lambda: [1, 2, 3, 6, 12, 24, 48, 96]
    )


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["lightgbm", "xgboost", "catboost"] = Field(default="lightgbm")
    parameters: dict = Field(default_factory=dict)  # override the defaults


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["binary", "ternary"] = Field(default="binary")
    horizon: NonNegativeInt = Field(default=0)  # > 0: label the change over h rows
    parameters: dict = Field(default_factory=dict)  # thresholds, see add_target


class Training(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_splits: PositiveInt = Field(default=365)  # number of walk-forward folds
    test_size: PositiveInt = Field(default=96)  # timestamps per test fold
    embargo: NonNegativeInt = Field(default=0)  # timestamps between train and test
    refit_every: PositiveInt = Field(default=1)  # retrain every n folds; 7 = weekly


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_path: Path = Field(default=Path("data/data.csv"))
    timezone: str = Field(default="UTC")  # zone of timestamps that have no offset
    schema: Schema = Field(default_factory=Schema)
    features: Features = Field(default_factory=Features)
    model: Model = Field(default_factory=Model)
    target: Target = Field(default_factory=Target)
    training: Training = Field(default_factory=Training)


def load_config(path) -> Config:
    """Read and check a YAML config. A relative data_path is relative to the file."""
    path = Path(path)
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config = Config.model_validate(values)
    config.data_path = path.parent / config.data_path
    return config
