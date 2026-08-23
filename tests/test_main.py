import numpy as np
import pytest

import saturn.main as main_module
from saturn.callbacks import store_fold_data, store_fold_data_ternary
from saturn.preprocessing import DataSchema, PreparedDataset
from saturn.results import ResultsCollector


class RecordingTrainer:
    dataset = None
    callback = None

    def __init__(self, dataset, model, split, callback, collector):
        type(self).dataset = dataset
        type(self).callback = callback

    def train(self):
        return None


def test_binary_main_path_uses_the_polars_preprocessing_pipeline(tmp_path, monkeypatch):
    data_path = tmp_path / "data.csv"
    data_path.write_text(
        "date,wind,solar,load,spread\n"
        "2024-01-01 00:00:00,1.0,0.0,10.0,-1.0\n"
        "2024-01-01 01:00:00,2.0,1.0,11.0,0.0\n"
        "2024-01-01 02:00:00,3.0,2.0,12.0,1.0\n"
        "2024-01-01 03:00:00,4.0,3.0,13.0,2.0\n"
    )

    monkeypatch.setattr(main_module, "ClassifierModel", RecordingTrainer)
    monkeypatch.setattr(main_module, "make_classification_report", lambda *args: None)
    monkeypatch.setattr(main_module, "plot_roc_curve", lambda *args: None)
    monkeypatch.setattr(main_module, "plot_feature_importances", lambda *args: None)
    monkeypatch.setattr(main_module, "make_trading_report", lambda frame: {})
    monkeypatch.setattr(main_module, "print_trading_report", lambda frame, report: None)
    monkeypatch.setattr(main_module, "plot_cummulative_pnl", lambda frame: None)

    main_module.main(data_path=str(data_path), model=object(), target_type="binary")

    dataset = RecordingTrainer.dataset
    assert isinstance(dataset, PreparedDataset)
    assert dataset.feature_names[:3] == ("wind", "solar", "load")
    assert "hour" in dataset.feature_names
    np.testing.assert_array_equal(dataset.target, [0, 0, 1, 1])
    assert dataset.metadata.columns == ["timestamp", "target_source"]


def test_chain_main_path_uses_the_polars_preprocessing_pipeline(tmp_path, monkeypatch):
    data_path = tmp_path / "data.csv"
    data_path.write_text(
        "date,wind,solar,load,spread\n"
        "2024-01-01 00:00:00,1.0,0.0,10.0,-3.0\n"
        "2024-01-01 01:00:00,2.0,1.0,11.0,-1.0\n"
        "2024-01-01 02:00:00,3.0,2.0,12.0,1.0\n"
        "2024-01-01 03:00:00,4.0,3.0,13.0,7.0\n"
    )

    monkeypatch.setattr(main_module, "ClassifierModel", RecordingTrainer)
    monkeypatch.setattr(main_module, "make_classification_report", lambda *args: None)
    monkeypatch.setattr(main_module, "plot_roc_curve", lambda *args: None)
    monkeypatch.setattr(main_module, "plot_feature_importances", lambda *args: None)
    monkeypatch.setattr(main_module, "make_trading_report", lambda frame: {})
    monkeypatch.setattr(main_module, "print_trading_report", lambda frame, report: None)
    monkeypatch.setattr(main_module, "plot_cummulative_pnl", lambda frame: None)

    main_module.main(data_path=str(data_path), model=object(), target_type="chain")

    dataset = RecordingTrainer.dataset
    assert isinstance(dataset, PreparedDataset)
    assert dataset.feature_names[:3] == ("wind", "solar", "load")
    assert "hour" in dataset.feature_names
    np.testing.assert_array_equal(
        dataset.target,
        [[0, 0], [0, 0], [0, 1], [1, 1]],
    )
    assert dataset.metadata.columns == ["timestamp", "target_source"]


def test_ternary_main_path_uses_polars_and_the_ternary_callback(tmp_path, monkeypatch):
    data_path = tmp_path / "data.csv"
    data_path.write_text(
        "date,wind,solar,load,spread\n"
        "2024-01-01 00:00:00,1.0,0.0,10.0,-0.02\n"
        "2024-01-01 01:00:00,2.0,1.0,11.0,-0.01\n"
        "2024-01-01 02:00:00,3.0,2.0,12.0,0.01\n"
        "2024-01-01 03:00:00,4.0,3.0,13.0,0.02\n"
    )

    monkeypatch.setattr(main_module, "ClassifierModel", RecordingTrainer)
    monkeypatch.setattr(main_module, "make_classification_report", lambda *args: None)
    monkeypatch.setattr(main_module, "plot_roc_curve", lambda *args: None)
    monkeypatch.setattr(main_module, "plot_feature_importances", lambda *args: None)
    monkeypatch.setattr(main_module, "make_trading_report", lambda frame: {})
    monkeypatch.setattr(main_module, "print_trading_report", lambda frame, report: None)
    monkeypatch.setattr(main_module, "plot_cummulative_pnl", lambda frame: None)

    main_module.main(data_path=str(data_path), model=object(), target_type="ternary")

    assert RecordingTrainer.callback is store_fold_data_ternary
    assert isinstance(RecordingTrainer.dataset, PreparedDataset)
    assert RecordingTrainer.dataset.feature_names[:3] == ("wind", "solar", "load")
    np.testing.assert_array_equal(RecordingTrainer.dataset.target, [-1, 0, 0, 1])


def test_prepare_dataset_uses_configured_column_names(tmp_path):
    data_path = tmp_path / "custom_columns.csv"
    data_path.write_text(
        "delivery_time,wind_forecast,price_delta\n"
        "2024-01-01 00:00:00,1.0,-2.0\n"
        "2024-01-01 01:00:00,2.0,0.0\n"
        "2024-01-01 02:00:00,3.0,4.0\n"
    )
    schema = DataSchema(
        timestamp="delivery_time",
        target_source="price_delta",
        target="direction",
        base_features=("wind_forecast",),
    )

    dataset = main_module.prepare_dataset(
        data_path=data_path,
        target_type="chain",
        use_time_features=False,
        use_periodic_features=False,
        use_rolling_features=False,
        use_lag_features=False,
        schema=schema,
    )

    assert dataset.feature_names == ("wind_forecast",)
    assert dataset.metadata.columns == ["timestamp", "target_source"]
    np.testing.assert_array_equal(
        dataset.target,
        [[0, 0], [0, 0], [1, 1]],
    )

    class PredictionModel:
        def predict(self, features):
            return np.zeros(len(features), dtype=np.int8)

        def predict_proba(self, features):
            return np.tile([0.8, 0.2], (len(features), 1))

    collector = ResultsCollector()
    store_fold_data(
        collector,
        PredictionModel(),
        dataset.features,
        dataset.target[:, 1],
        dataset.metadata,
    )

    np.testing.assert_array_equal(
        collector.timestamp,
        dataset.metadata["timestamp"].to_numpy(),
    )
    assert collector.pnl == [2.0, 0.0, -4.0]


def test_transformed_features_require_explicit_columns(tmp_path):
    data_path = tmp_path / "data.csv"
    data_path.write_text(
        "date,wind,spread\n"
        "2024-01-01 00:00:00,1.0,-1.0\n"
        "2024-01-01 01:00:00,2.0,1.0\n"
    )

    with pytest.raises(ValueError, match="lag_columns must be provided"):
        main_module.prepare_dataset(
            data_path=data_path,
            target_type="binary",
            use_time_features=False,
            use_periodic_features=False,
            use_rolling_features=False,
            use_lag_features=True,
        )
