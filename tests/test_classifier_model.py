import datetime
from collections import defaultdict

import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest
from sklearn.model_selection import TimeSeriesSplit

from saturn.model import ClassifierModel
from saturn.preprocessing import PreparedDataset
from saturn.report import (
    store_fold_data,
    store_fold_data_chain,
    store_fold_data_ternary,
)


FEATURE_NAMES = (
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


class RecordingModel:
    def __init__(self):
        self.fit_shapes = []

    def fit(self, features, target):
        self.fit_shapes.append((features.shape, target.shape))

    def predict(self, features):
        return np.zeros(features.shape[0], dtype=np.int8)


def test_classifier_model_slices_a_prepared_dataset_with_numpy_indices():
    dataset = PreparedDataset(
        features=np.arange(24, dtype=float).reshape(8, 3),
        target=np.array([0, 1, 0, 1, 0, 1, 0, 1]),
        metadata=pl.DataFrame(
            {
                "date": pl.date_range(
                    start=datetime.date(2024, 1, 1),
                    end=datetime.date(2024, 1, 8),
                    eager=True,
                ),
                "spread": np.arange(8, dtype=float),
            }
        ),
        feature_names=("wind", "solar", "load"),
    )
    model = RecordingModel()
    observed_folds = []

    def callback(collector, fitted_model, features, target, metadata, feature_names):
        observed_folds.append(
            (features.copy(), target.copy(), metadata.clone(), feature_names)
        )

    trainer = ClassifierModel(
        dataset,
        model,
        TimeSeriesSplit(n_splits=2, test_size=2),
        callback,
        defaultdict(list),
    )

    trainer.train(show_progress=False)

    assert model.fit_shapes == [((4, 3), (4,)), ((6, 3), (6,))]
    assert len(observed_folds) == 2
    np.testing.assert_array_equal(observed_folds[0][0], dataset.features[4:6])
    np.testing.assert_array_equal(observed_folds[1][1], dataset.target[6:8])
    assert observed_folds[0][2].equals(dataset.metadata[4:6])
    assert observed_folds[0][3] == dataset.feature_names


def test_classifier_model_requires_a_prepared_dataset():
    with pytest.raises(TypeError, match="PreparedDataset"):
        ClassifierModel(
            np.ones((4, 2)),
            RecordingModel(),
            TimeSeriesSplit(n_splits=2),
            lambda *args: None,
            defaultdict(list),
        )


class BinaryPredictionModel:
    def predict(self, features):
        return np.array([0, 1])

    def predict_proba(self, features):
        return np.array([[0.8, 0.2], [0.2, 0.8]])


class ChainPredictionModel:
    def predict(self, features):
        return np.array([[0, 0], [1, 1]])

    def predict_proba(self, features):
        return np.array([[0.2, 0.3], [0.8, 0.7]])


class TernaryPredictionModel:
    classes_ = np.array([1, -1, 0])

    def predict(self, features):
        return np.array([-1, 0, 1])

    def predict_proba(self, features):
        return np.array(
            [
                [0.1, 0.8, 0.1],
                [0.2, 0.2, 0.6],
                [0.8, 0.1, 0.1],
            ]
        )


def _callback_inputs():
    features = np.arange(20, dtype=float).reshape(2, 10)
    metadata = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)],
            "spread": [-2.0, 3.0],
        }
    )
    return features, metadata


def test_binary_callback_reads_numpy_features_and_polars_metadata():
    features, metadata = _callback_inputs()
    collector = defaultdict(list)

    store_fold_data(
        collector,
        BinaryPredictionModel(),
        features,
        np.array([0, 1]),
        metadata,
        FEATURE_NAMES,
    )

    assert collector["hour"] == [0.0, 10.0]
    assert collector["actuals"] == [0, 1]
    assert collector["predictions"] == [0, 1]
    assert collector["pnl"] == [2.0, 3.0]


def test_chain_callback_reads_two_dimensional_numpy_targets():
    features, metadata = _callback_inputs()
    collector = defaultdict(list)

    store_fold_data_chain(
        collector,
        ChainPredictionModel(),
        features,
        np.array([[0, 0], [1, 1]]),
        metadata,
        FEATURE_NAMES,
    )

    assert collector["first_stage_actual"] == [0, 1]
    assert collector["second_stage_actual"] == [0, 1]
    assert collector["first_stage_pred"] == [0, 1]
    assert collector["pnl"] == [2.0, 3.0]


def test_ternary_callback_uses_named_classes_for_short_and_long_signals():
    features = np.arange(30, dtype=float).reshape(3, 10)
    metadata = pl.DataFrame(
        {
            "date": [
                datetime.date(2024, 1, 1),
                datetime.date(2024, 1, 2),
                datetime.date(2024, 1, 3),
            ],
            "spread": [-2.0, 0.2, 3.0],
        }
    )
    collector = defaultdict(list)

    store_fold_data_ternary(
        collector,
        TernaryPredictionModel(),
        features,
        np.array([-1, 0, 1]),
        metadata,
        FEATURE_NAMES,
    )

    assert collector["predictions"] == [-1, 0, 1]
    assert collector["short_probabilities"] == [0.8, 0.2, 0.1]
    assert collector["neutral_probabilities"] == [0.1, 0.6, 0.1]
    assert collector["long_probabilities"] == [0.1, 0.2, 0.8]
    assert collector["long_pnl"] == [0.0, 0.0, 3.0]
    assert collector["short_pnl"] == [2.0, 0.0, 0.0]
    assert collector["pnl"] == [2.0, 0.0, 3.0]


def test_ternary_model_uses_multiclass_report_and_roc(tmp_path, monkeypatch):
    target = np.array([-1, 0, 1, -1, 0, 1])
    dataset = PreparedDataset(
        features=np.arange(6, dtype=float).reshape(6, 1),
        target=target,
        metadata=pl.DataFrame(
            {
                "date": pl.date_range(
                    start=datetime.date(2024, 1, 1),
                    end=datetime.date(2024, 1, 6),
                    eager=True,
                ),
                "spread": [-2.0, 0.0, 2.0, -1.0, 0.0, 1.0],
            }
        ),
        feature_names=("wind",),
    )
    collector = defaultdict(list)
    collector.update(
        {
            "actuals": target.tolist(),
            "predictions": [-1, 0, 1, 0, 0, 1],
            "short_probabilities": [0.8, 0.1, 0.1, 0.4, 0.2, 0.1],
            "neutral_probabilities": [0.1, 0.8, 0.1, 0.5, 0.6, 0.2],
            "long_probabilities": [0.1, 0.1, 0.8, 0.1, 0.2, 0.7],
        }
    )
    trainer = ClassifierModel(
        dataset,
        TernaryPredictionModel(),
        TimeSeriesSplit(n_splits=2),
        store_fold_data_ternary,
        collector,
    )
    report_path = tmp_path / "ternary_report.txt"
    shown_figures = []
    monkeypatch.setattr(go.Figure, "show", lambda figure: shown_figures.append(figure))

    trainer.make_report(print_report=False, save_path=report_path)
    trainer.plot_roc_curve()

    report = report_path.read_text()
    assert "Ternary Classification Report" in report
    assert "Macro F1" in report
    assert "short (-1), neutral (0), long (1)" in report
    assert len(shown_figures) == 1
    assert len(shown_figures[0].data) == 4
