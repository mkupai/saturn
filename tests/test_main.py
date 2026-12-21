import numpy as np
import polars as pl

from saturn.config import Config, Features, Model, Roles, Target, Training
from saturn.main import run
from saturn.predict import predict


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
    run_dir = run(small_config(tmp_path), output_dir=tmp_path / "runs")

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

    first = run(config, output_dir=tmp_path / "first")
    second = run(config, output_dir=tmp_path / "second")

    assert pl.read_parquet(first / "predictions.parquet").equals(
        pl.read_parquet(second / "predictions.parquet")
    )


def test_predict_scores_the_newest_row_whose_outcome_is_unknown(tmp_path):
    config = small_config(tmp_path).model_copy(update={"target": Target(horizon=1)})
    run_dir = run(config, output_dir=tmp_path / "runs")

    predictions = predict(run_dir)

    newest = pl.read_csv(config.data_path, try_parse_dates=True)["date"].max()
    assert predictions.columns == ["timestamp", "predicted", "prob_0", "prob_1"]
    assert predictions["timestamp"].dt.replace_time_zone(None).to_list() == [newest]
    assert predictions["predicted"].item() in (0, 1)
    # The backtest stops where labels stop, one row before the newest one.
    backtest = pl.read_parquet(run_dir / "predictions.parquet")
    assert backtest["timestamp"].max() < predictions["timestamp"].item()
    assert len(list((run_dir / "predictions").glob("*/predictions.parquet"))) == 1
