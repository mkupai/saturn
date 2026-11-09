from pathlib import Path

import pytest

from saturn.preprocessing import RunConfig, load_config


def test_run_config_builds_nested_classes_from_a_mapping():
    config = RunConfig.from_mapping(
        {
            "data_path": "prices.csv",
            "schema": {
                "timestamp": "delivery_time",
                "target_source": "price_delta",
                "base_features": ["wind"],
                "rolling_columns": ["wind"],
                "lag_columns": ["wind"],
            },
            "features": {
                "calendar": False,
                "rolling_windows": [3, 6],
                "lags": [1, 2],
            },
            "model": {"name": "xgboost", "parameters": {"max_depth": 4}},
            "target": {"name": "ternary"},
            "training": {"n_splits": 10, "test_size": 24, "embargo": 4},
        }
    )

    assert config.data_path == Path("prices.csv")
    assert config.schema.rolling_columns == ("wind",)
    assert config.schema.lag_columns == ("wind",)
    assert config.features.rolling_windows == (3, 6)
    assert config.features.lags == (1, 2)
    assert config.model.parameters == {"max_depth": 4}
    assert config.target.name == "ternary"
    assert config.training.n_splits == 10
    assert config.training.embargo == 4


def test_training_config_defaults_to_no_embargo_and_rejects_negative_values():
    assert RunConfig().training.embargo == 0
    with pytest.raises(ValueError, match="embargo"):
        RunConfig.from_mapping({"training": {"embargo": -1}})


def test_load_config_resolves_data_path_from_yaml_directory(tmp_path):
    config_path = tmp_path / "configs" / "run.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        "data_path: ../data/prices.csv\n"
        "schema:\n"
        "  base_features: [wind, solar]\n"
        "features:\n"
        "  calendar: false\n"
    )

    config = load_config(config_path)

    assert config.data_path == config_path.parent / "../data/prices.csv"
    assert config.schema.base_features == ("wind", "solar")
    assert config.features.calendar is False


def test_run_config_rejects_unknown_top_level_fields():
    with pytest.raises(ValueError, match="Unknown configuration fields"):
        RunConfig.from_mapping({"unknown": True})


def test_timezone_defaults_to_utc_and_survives_load_config(tmp_path):
    config_path = tmp_path / "run.yaml"
    config_path.write_text("data_path: data.csv\ntimezone: Europe/Berlin\n")

    assert RunConfig().timezone == "UTC"
    assert load_config(config_path).timezone == "Europe/Berlin"
