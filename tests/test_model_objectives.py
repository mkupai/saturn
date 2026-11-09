import datetime

import numpy as np
import polars as pl
import pytest

from saturn import registry
from saturn.model import LabelEncodedClassifier
from saturn.postprocessing import ResultsCollector, store_fold_data_ternary
from saturn.postprocessing.report import _model_name

# Keep the real models tiny so the tests stay fast and write no files.
FAST_PARAMETERS = {
    "xgboost": {"n_estimators": 5},
    "lightgbm": {"n_estimators": 5, "min_child_samples": 1},
    "catboost": {"iterations": 5, "allow_writing_files": False},
}


class RecordingEstimator:
    feature_importances_ = np.array([1.0])

    def __init__(self, n_classes):
        self.n_classes = n_classes

    def fit(self, features, target):
        self.fitted_labels = np.asarray(target)
        return self

    def predict(self, features):
        return np.array([0, 2, 1])[: len(features)]

    def predict_proba(self, features):
        return np.full((len(features), self.n_classes), 1 / self.n_classes)


def test_label_encoded_classifier_encodes_and_decodes_ternary_labels():
    model = LabelEncodedClassifier(RecordingEstimator)

    model.fit(np.zeros((5, 1)), np.array([-1, 0, 1, 1, -1]))

    assert model.estimator_.n_classes == 3
    np.testing.assert_array_equal(model.estimator_.fitted_labels, [0, 1, 2, 2, 0])
    np.testing.assert_array_equal(model.classes_, [-1, 0, 1])
    np.testing.assert_array_equal(model.predict(np.zeros((3, 1))), [-1, 1, 0])
    assert model.predict_proba(np.zeros((2, 1))).shape == (2, 3)
    np.testing.assert_array_equal(model.feature_importances_, [1.0])


def test_label_encoded_classifier_uses_the_classes_present_in_the_fold():
    model = LabelEncodedClassifier(RecordingEstimator)

    model.fit(np.zeros((4, 1)), np.array([0, 1, 1, 0]))

    assert model.estimator_.n_classes == 2
    np.testing.assert_array_equal(model.classes_, [0, 1])


def test_label_encoded_classifier_rejects_a_single_class():
    with pytest.raises(ValueError, match="at least two classes"):
        LabelEncodedClassifier(RecordingEstimator).fit(
            np.zeros((3, 1)), np.array([1, 1, 1])
        )


@pytest.mark.parametrize(
    ("factory", "n_classes", "parameter", "expected"),
    [
        (registry._xgboost_estimator, 2, "objective", "binary:logistic"),
        (registry._xgboost_estimator, 3, "objective", "multi:softprob"),
        (registry._lightgbm_estimator, 2, "objective", "binary"),
        (registry._lightgbm_estimator, 3, "objective", "multiclass"),
        (registry._catboost_estimator, 2, "loss_function", "Logloss"),
        (registry._catboost_estimator, 3, "loss_function", "MultiClass"),
    ],
)
def test_model_objective_follows_the_number_of_classes(
    factory, n_classes, parameter, expected
):
    assert factory({}, n_classes).get_params()[parameter] == expected


def test_user_parameters_override_the_objective_defaults():
    estimator = registry._lightgbm_estimator({"objective": "multiclassova"}, 3)

    assert estimator.get_params()["objective"] == "multiclassova"


@pytest.mark.parametrize("model_name", ["xgboost", "lightgbm", "catboost"])
@pytest.mark.parametrize("labels", [(0, 1), (-1, 0, 1)])
def test_registered_models_train_on_binary_and_ternary_targets(model_name, labels):
    rng = np.random.default_rng(0)
    features = rng.normal(size=(90, 3))
    target = np.resize(np.asarray(labels), 90)

    model, _ = registry.create_model(model_name, FAST_PARAMETERS[model_name])
    model.fit(features, target)

    probabilities = model.predict_proba(features)
    np.testing.assert_array_equal(model.classes_, labels)
    assert set(model.predict(features)).issubset(labels)
    assert probabilities.shape == (90, len(labels))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert len(model.feature_importances_) == 3
    assert _model_name(model) == type(model.estimator_).__name__


def test_ternary_callback_works_with_a_real_fitted_model():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(60, 2))
    target = np.resize(np.array([-1, 0, 1]), 60)
    model, _ = registry.create_model("lightgbm", FAST_PARAMETERS["lightgbm"])
    model.fit(features, target)
    metadata = pl.DataFrame(
        {
            "timestamp": [
                datetime.datetime(2024, 1, 1) + datetime.timedelta(hours=hour)
                for hour in range(3)
            ],
            "target_source": [-2.0, 0.0, 3.0],
        }
    )
    collector = ResultsCollector()

    store_fold_data_ternary(collector, model, features[:3], target[:3], metadata)

    assert set(collector.predictions).issubset({-1, 0, 1})
    assert len(collector.probabilities) == 3
    assert all(len(row) == 3 for row in collector.probabilities)
