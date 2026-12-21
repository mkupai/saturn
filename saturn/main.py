"""Run the whole pipeline: python -m saturn.main --config config.yaml"""

import argparse
from datetime import datetime
from pathlib import Path

import joblib
import polars as pl
import yaml

from . import evaluate
from .config import load_config
from .data import load_data
from .features import build_dataset
from .train import fit, walk_forward


def run(config, output_dir="runs"):
    """Load data, build features, train walk-forward and save the results.

    Everything goes to a new folder output_dir/<date_time>: the config used,
    predictions.parquet, report.txt, the plots as HTML and model.joblib, the
    model saturn.predict uses. Returns that folder.
    """
    run_dir = Path(output_dir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True)

    roles = config.roles
    raw = load_data(
        config.data_path, roles.timestamp, config.timezone, roles.group_columns
    )
    data, feature_names = build_dataset(raw, config)
    # Rows without a label (the newest ones) can't be learned from or scored.
    labelled = data.filter(pl.col(roles.target).is_not_null())

    # Backtest: how good is the method? It predicts past blocks of time and
    # compares them with what happened.
    predictions, _ = walk_forward(labelled, feature_names, config)

    # The model saturn.predict uses: the same method, trained on every
    # labelled row, including the last block the backtest only tested on.
    model, labels = fit(
        labelled.select(feature_names).to_numpy(),
        labelled[roles.target].to_numpy(),
        config,
    )

    report = "\n\n".join(
        [
            evaluate.classification_report(
                predictions,
                type(model).__name__,
                roles.group_columns,
                config.target.horizon,
            ),
        ]
    )
    print(report)

    # The data path is saved absolute: predict reads this config from inside
    # the run folder, where a relative path would point to the wrong place.
    settings = config.model_dump(mode="json")
    settings["data_path"] = str(config.data_path.resolve())
    (run_dir / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    (run_dir / "report.txt").write_text(report)
    predictions.write_parquet(run_dir / "predictions.parquet")
    evaluate.plot_roc(predictions).write_html(run_dir / "roc.html")
    evaluate.plot_feature_importances(model, feature_names).write_html(
        run_dir / "feature_importances.html"
    )
    joblib.dump(
        {"model": model, "features": feature_names, "labels": labels},
        run_dir / "model.joblib",
    )

    print(f"\nSaved to {run_dir}")

    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    run(load_config(parser.parse_args().config))
