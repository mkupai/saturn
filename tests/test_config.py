from pathlib import Path

import pytest
from pydantic import ValidationError

from saturn.config import Config, load_config


def test_load_config_reads_every_section(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text(
        "data_path: prices.csv\n"
        "timezone: Europe/Berlin\n"
        "roles:\n"
        "  timestamp: delivery_time\n"
        "  base_features: [wind]\n"
        "  lag_columns: [wind]\n"
        "features: {calendar: [hour, is_holiday], lags: [1, 2]}\n"
        "model: {name: xgboost, parameters: {max_depth: 4}}\n"
        "target: {name: ternary}\n"
        "training: {n_splits: 10, test_size: 24, embargo: 4}\n"
    )

    config = load_config(path)

    assert config.data_path == tmp_path / "prices.csv"
    assert config.timezone == "Europe/Berlin"
    assert config.roles.timestamp == "delivery_time"
    assert config.roles.lag_columns == ["wind"]
    assert config.features.calendar == ["hour", "is_holiday"]
    assert config.features.lags == [1, 2]
    assert config.model.parameters == {"max_depth": 4}
    assert config.target.name == "ternary"
    assert config.training.embargo == 4


def test_defaults_match_the_spread_setup():
    config = Config()

    assert config.timezone == "UTC"
    assert config.roles.target_source == "spread"
    assert config.target.name == "binary"
    assert config.target.horizon == 0
    assert config.training.embargo == 0


def test_an_absolute_data_path_is_kept(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("data_path: /data/prices.csv\n")

    assert load_config(path).data_path == Path("/data/prices.csv")


@pytest.mark.parametrize(
    "yaml_text",
    [
        "unknown_section: 1\n",
        "roles: {timestamps: date}\n",
        "features: {calendar: [hour, day_of_weak]}\n",
        "features: {calendar: true}\n",
        "features: {rolling_statistics: [mean, variance]}\n",
    ],
)
def test_typos_in_the_config_fail_loudly(tmp_path, yaml_text):
    path = tmp_path / "run.yaml"
    path.write_text(yaml_text)

    with pytest.raises(ValidationError):
        load_config(path)


def test_the_repository_config_loads():
    config = load_config(Path(__file__).parent.parent / "config.yaml")

    assert config.roles.base_features == ["wind", "solar", "load"]
