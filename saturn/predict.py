"""Predict the newest rows with a trained run.

Running from terminal:  python -m saturn.predict --run runs/<date_time>
Running from Python:  from saturn.predict import predict; predict("runs/<date_time>")
"""

import argparse
from datetime import datetime
from pathlib import Path

import joblib
import polars as pl

from saturn.config import load_config
from saturn.data import load_data
from saturn.features import build_dataset


def predict(run_dir):
    """Predict the newest timestamp of each group with the model saved in run_dir.

    Saves the predictions to run_dir/predictions/<date_time>/predictions.parquet
    and returns them as a table.
    """
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    saved = joblib.load(run_dir / "model.joblib")
    roles = config.roles

    # Build the features exactly as in training: same data file, same code.
    raw = load_data(
        config.data_path, roles.timestamp, config.timezone, roles.group_columns
    )
    data, feature_names = build_dataset(raw, config)
    if feature_names != saved["features"]:
        raise ValueError("The features differ from those the model was trained on.")

    # The newest timestamp of each group: its outcome is not known yet,
    # which is why it is predicted.
    newest = pl.col(roles.timestamp).max()
    if roles.group_columns:
        newest = newest.over(roles.group_columns)
    latest = data.filter(pl.col(roles.timestamp) == newest)

    # One row per newest row, one column per label (in the order of `labels`).
    features = latest.select(feature_names).to_numpy()
    probabilities = saved["model"].predict_proba(features)
    labels = saved["labels"]

    # For each row, the column with the highest probability (e.g. [2, 0]),
    # turned into the real label it stands for (e.g. [1, -1]).
    best_column = probabilities.argmax(axis=1)
    predicted = labels[best_column]

    # Who and when: the timestamp and the group columns of the newest rows.
    predictions = latest.select([roles.timestamp] + roles.group_columns)
    predictions = predictions.rename({roles.timestamp: "timestamp"})
    predictions = predictions.with_columns(pl.Series("predicted", predicted))

    # One probability column per label, e.g. prob_-1, prob_0, prob_1.
    for column, label in enumerate(labels):
        probability = probabilities[:, column]
        predictions = predictions.with_columns(pl.Series(f"prob_{label}", probability))

    out_dir = run_dir / "predictions" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True)
    predictions.write_parquet(out_dir / "predictions.parquet")
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Run folder made by saturn.main.")
    print(predict(parser.parse_args().run))


if __name__ == "__main__":
    main()
