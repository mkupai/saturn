"""Run the whole pipeline: python -m saturn.main --config config.yaml"""

import argparse
from pathlib import Path

from . import evaluate
from .config import load_config
from .data import load_data
from .features import build_dataset
from .train import walk_forward


def run(config, show_plots=True, report_path="classification_report.txt"):
    """Load data, build features, train walk-forward, print the reports.

    Returns the predictions table (with trading signals and PnL).
    """
    schema = config.schema
    raw = load_data(
        config.data_path, schema.timestamp, config.timezone, schema.group_columns
    )
    data, feature_names = build_dataset(raw, config)
    predictions, model = walk_forward(data, feature_names, config)
    predictions = evaluate.add_trading_signals(predictions)

    report = evaluate.classification_report(
        predictions, type(model).__name__, schema.group_columns
    )
    print(report)
    Path(report_path).write_text(report)
    evaluate.print_trading_report(predictions, evaluate.trading_report(predictions))

    if show_plots:
        evaluate.plot_roc(predictions)
        evaluate.plot_feature_importances(model, feature_names)
        evaluate.plot_cumulative_pnl(predictions)
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    run(load_config(parser.parse_args().config))
