import datetime

import numpy as np
import polars as pl
import pytest
from sklearn.model_selection import TimeSeriesSplit

import saturn.train
from saturn.config import Config, Features, Model, Roles, Target, Training
from saturn.models import make_model
from saturn.train import time_splits, walk_forward, train
from saturn.predict import predict


# Tiny models so the tests are fast.
FAST = {
    "lightgbm": {"n_estimators": 5, "min_child_samples": 1},
    "xgboost": {"n_estimators": 5},
    "catboost": {"iterations": 5},
}


def days(count):
    start = datetime.datetime(2024, 1, 1)
    return np.array([start + datetime.timedelta(days=day) for day in range(count)])


def test_single_series_splits_match_sklearn():
    ours = time_splits(days(10), n_splits=3, test_size=2)
    expected = TimeSeriesSplit(n_splits=3, test_size=2).split(np.zeros((10, 1)))

    for (train, test), (expected_train, expected_test) in zip(
        ours, expected, strict=True
    ):
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(test, expected_test)


def test_groups_never_share_a_timestamp_between_train_and_test():
    timestamps = np.repeat(days(6), 2)  # two groups, rows interleaved

    splits = time_splits(timestamps, n_splits=2, test_size=2)

    for train, test in splits:
        assert timestamps[train].max() < timestamps[test].min()
    np.testing.assert_array_equal(splits[0][1], [4, 5, 6, 7])
    np.testing.assert_array_equal(splits[1][1], [8, 9, 10, 11])


def test_embargo_leaves_a_gap_before_the_test_block():
    splits = time_splits(days(10), n_splits=2, test_size=2, embargo=3)

    np.testing.assert_array_equal(splits[0][0], [0, 1, 2])  # days 3-5 left out
    np.testing.assert_array_equal(splits[0][1], [6, 7])


def test_too_few_timestamps_is_an_error():
    with pytest.raises(ValueError, match="Not enough timestamps"):
        time_splits(days(5), n_splits=2, test_size=2, embargo=1)


@pytest.mark.parametrize(
    ("name", "n_classes", "setting", "expected"),
    [
        ("lightgbm", 2, "objective", "binary"),
        ("lightgbm", 3, "objective", "multiclass"),
        ("xgboost", 2, "objective", "binary:logistic"),
        ("xgboost", 3, "objective", "multi:softprob"),
        ("catboost", 2, "loss_function", "Logloss"),
        ("catboost", 3, "loss_function", "MultiClass"),
    ],
)
def test_objective_follows_the_number_of_classes(name, n_classes, setting, expected):
    assert make_model(name, n_classes).get_params()[setting] == expected


def test_config_parameters_override_defaults_and_unknown_models_fail():
    model = make_model("lightgbm", 3, {"objective": "multiclassova"})

    assert model.get_params()["objective"] == "multiclassova"
    with pytest.raises(ValueError, match="Unknown model"):
        make_model("random_forest", 2)


def dataset(labels):
    rng = np.random.default_rng(0)
    count = len(labels)
    return pl.DataFrame(
        {
            "date": days(count),
            "spread": rng.normal(size=count),
            "target": np.asarray(labels, dtype=np.int8),
            "a": rng.normal(size=count),
            "b": rng.normal(size=count),
        }
    )


@pytest.mark.parametrize("model_name", ["lightgbm", "xgboost", "catboost"])
@pytest.mark.parametrize("label_set", [(0, 1), (-1, 0, 1)])
def test_walk_forward_with_real_models(model_name, label_set):
    data = dataset(np.resize(label_set, 60))
    config = Config(
        model=Model(name=model_name, parameters=FAST[model_name]),
        training=Training(n_splits=2, test_size=5),
    )

    predictions, model = walk_forward(data, ["a", "b"], config, show_progress=False)

    probability_columns = [f"prob_{label}" for label in label_set]
    assert predictions.columns[:4] == ["timestamp", "actual", "predicted", "fold"]
    assert predictions.columns[4:] == probability_columns
    assert predictions.height == 10
    assert predictions["fold"].to_list() == [0] * 5 + [1] * 5
    assert set(predictions["predicted"]).issubset(label_set)
    np.testing.assert_allclose(
        predictions.select(probability_columns).sum_horizontal(), 1.0
    )
    assert len(model.feature_importances_) == 2


def test_a_label_missing_from_a_fold_gets_zero_probability(monkeypatch):
    seen = []

    class TwoClassModel:
        def __init__(self, n_classes):
            seen.append(n_classes)

        def fit(self, features, labels):
            pass

        def predict_proba(self, features):
            return np.tile([0.3, 0.7], (len(features), 1))

    monkeypatch.setattr(
        saturn.train,
        "make_model",
        lambda name, n_classes, parameters: TwoClassModel(n_classes),
    )
    # Label -1 only appears in the last (test) rows.
    data = dataset([0, 1] * 5 + [-1, -1])
    config = Config(training=Training(n_splits=1, test_size=2))

    predictions, _ = walk_forward(data, ["a"], config, show_progress=False)

    assert seen == [2]
    assert predictions["prob_-1"].to_list() == [0.0, 0.0]
    assert predictions["prob_1"].to_list() == [0.7, 0.7]
    assert predictions["predicted"].to_list() == [1, 1]


def test_refit_every_retrains_only_every_n_folds(monkeypatch):
    fits = []

    class CountingModel:
        def __init__(self, n_classes):
            pass

        def fit(self, features, labels):
            fits.append(len(labels))

        def predict_proba(self, features):
            return np.tile([0.5, 0.5], (len(features), 1))

    monkeypatch.setattr(
        saturn.train,
        "make_model",
        lambda name, n_classes, parameters: CountingModel(n_classes),
    )
    data = dataset([0, 1] * 10)
    config = Config(training=Training(n_splits=5, test_size=2, refit_every=2))

    predictions, _ = walk_forward(data, ["a"], config, show_progress=False)

    assert fits == [10, 14, 18]  # folds 0, 2 and 4 retrain
    assert predictions.height == 10  # every fold is still predicted


@pytest.mark.parametrize(("embargo", "train_rows"), [(0, 15), (5, 13)])
def test_embargo_is_at_least_the_horizon(monkeypatch, embargo, train_rows):
    fits = []

    class CountingModel:
        def __init__(self, n_classes):
            pass

        def fit(self, features, labels):
            fits.append(len(labels))

        def predict_proba(self, features):
            return np.tile([0.5, 0.5], (len(features), 1))

    monkeypatch.setattr(
        saturn.train,
        "make_model",
        lambda name, n_classes, parameters: CountingModel(n_classes),
    )
    config = Config(
        target=Target(horizon=3),
        training=Training(n_splits=1, test_size=2, embargo=embargo),
    )

    # 20 rows, test rows 18-19; a label at row r uses row r + 3.
    walk_forward(dataset([0, 1] * 10), ["a"], config, show_progress=False)

    assert fits == [train_rows]

def small_config(tmp_path):
    rng = np.random.default_rng(0)
    rows = [
        f"2024-01-01 {hour:02d}:{minute:02d}:00,{rng.normal():.3f},{rng.normal():.3f}"
        for hour in range(24)
        for minute in (0, 15, 30, 45)
    ]
    data_path = tmp_path / "data.csv"
    data_path.write_text("date,wind,spread\n" + "\n".join(rows) + "\n")
    return Config(
        data_path=data_path,
        timezone="Europe/Berlin",
        roles=Roles(base_features=["wind"], lag_columns=["spread"]),
        features=Features(lags=[1, 4]),
        model=Model(parameters={"n_estimators": 5, "min_child_samples": 1}),
        training=Training(n_splits=2, test_size=8),
    )


def test_run_saves_everything_to_a_run_folder(tmp_path, capsys):
    run_dir = train(small_config(tmp_path), output_dir=tmp_path / "runs")

    saved = {path.name for path in run_dir.iterdir()}
    assert saved == {
        "config.yaml",
        "report.txt",
        "predictions.parquet",
        "roc.html",
        "feature_importances.html",
        "model.joblib",
    }
    predictions = pl.read_parquet(run_dir / "predictions.parquet")
    assert predictions.height == 16
    assert "Baseline accuracy" in (run_dir / "report.txt").read_text()
    assert "timezone: Europe/Berlin" in (run_dir / "config.yaml").read_text()


def test_two_runs_with_the_same_config_give_the_same_predictions(tmp_path):
    config = small_config(tmp_path)

    first = train(config, output_dir=tmp_path / "first")
    second = train(config, output_dir=tmp_path / "second")

    assert pl.read_parquet(first / "predictions.parquet").equals(
        pl.read_parquet(second / "predictions.parquet")
    )


def test_predict_scores_the_newest_row_whose_outcome_is_unknown(tmp_path):
    config = small_config(tmp_path).model_copy(update={"target": Target(horizon=1)})
    run_dir = train(config, output_dir=tmp_path / "runs")

    predictions = predict(run_dir)

    newest = pl.read_csv(config.data_path, try_parse_dates=True)["date"].max()
    assert predictions.columns == ["timestamp", "predicted", "prob_0", "prob_1"]
    assert predictions["timestamp"].dt.replace_time_zone(None).to_list() == [newest]
    assert predictions["predicted"].item() in (0, 1)
    # The backtest stops where labels stop, one row before the newest one.
    backtest = pl.read_parquet(run_dir / "predictions.parquet")
    assert backtest["timestamp"].max() < predictions["timestamp"].item()
    assert len(list((run_dir / "predictions").glob("*/predictions.parquet"))) == 1
