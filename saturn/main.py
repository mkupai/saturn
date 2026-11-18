"""Run the whole pipeline: python -m saturn.main --config config.yaml"""

import argparse
import dataclasses
from datetime import datetime
from pathlib import Path

import yaml

from . import evaluate
from .config import load_config
from .data import load_data
from .features import build_dataset
from .train import walk_forward


def run(config, output_dir="runs"):
    """Load data, build features, train walk-forward and save the results.

    Everything goes to a new folder output_dir/<date_time>: the config used,
    predictions.parquet, report.txt and the plots as HTML. Returns that folder.
    """
    run_dir = Path(output_dir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True)

    schema = config.schema
    raw = load_data(
        config.data_path, schema.timestamp, config.timezone, schema.group_columns
    )
    data, feature_names = build_dataset(raw, config)
    predictions, model = walk_forward(data, feature_names, config)
    predictions = evaluate.add_trading_signals(predictions)

    report = "\n\n".join(
        [
            evaluate.classification_report(
                predictions,
                type(model).__name__,
                schema.group_columns,
                config.target.horizon,
            ),
            evaluate.format_trading_report(
                predictions, evaluate.trading_report(predictions)
            ),
        ]
    )
    print(report)

    settings = dataclasses.asdict(config) | {"data_path": str(config.data_path)}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    (run_dir / "report.txt").write_text(report)
    predictions.write_parquet(run_dir / "predictions.parquet")
    evaluate.plot_roc(predictions).write_html(run_dir / "roc.html")
    evaluate.plot_feature_importances(model, feature_names).write_html(
        run_dir / "feature_importances.html"
    )
    evaluate.plot_cumulative_pnl(predictions).write_html(run_dir / "cumulative_pnl.html")
    print(f"\nSaved to {run_dir}")
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    run(load_config(parser.parse_args().config))
