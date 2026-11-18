import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest

from saturn import evaluate


def predictions(actual, predicted, probabilities, labels, source=None, timestamps=None):
    count = len(actual)
    start = datetime.datetime(2024, 1, 1)
    data = {
        "timestamp": timestamps or [start + datetime.timedelta(hours=h) for h in range(count)],
        "source": source or [1.0] * count,
        "actual": actual,
        "predicted": predicted,
        "fold": [0] * count,
    }
    for i, label in enumerate(labels):
        data[f"prob_{label}"] = [row[i] for row in probabilities]
    return pl.DataFrame(data)


def test_binary_signals_go_long_above_and_short_below_the_threshold():
    table = predictions(
        [1, 0, 1],
        [1, 0, 0],
        [[0.2, 0.8], [0.8, 0.2], [0.5, 0.5]],
        [0, 1],
        source=[2.0, -3.0, 5.0],
    )

    signals = evaluate.add_trading_signals(table)

    assert signals["long_signal"].to_list() == [1, 0, 0]
    assert signals["short_signal"].to_list() == [0, -1, 0]
    assert signals["pnl"].to_list() == [2.0, 3.0, 0.0]


def test_ternary_signals_use_the_lowest_and_highest_label():
    table = predictions(
        [-1, 0, 1],
        [-1, 0, 1],
        [[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.1, 0.8]],
        [-1, 0, 1],
        source=[-2.0, 0.2, 3.0],
    )

    signals = evaluate.add_trading_signals(table)

    assert signals["long_pnl"].to_list() == [0.0, 0.0, 3.0]
    assert signals["short_pnl"].to_list() == [2.0, 0.0, 0.0]


def test_classification_report_binary_and_ternary():
    binary = predictions([0, 1, 0, 1], [0, 1, 1, 1], [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]], [0, 1])
    ternary = predictions(
        [-1, 0, 1, -1, 0, 1],
        [-1, 0, 1, 0, 0, 1],
        [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.4, 0.5, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]],
        [-1, 0, 1],
    )

    binary_text = evaluate.classification_report(binary, "LGBMClassifier")
    ternary_text = evaluate.classification_report(ternary)

    assert "LGBMClassifier" in binary_text
    assert "AUC: 1.000" in binary_text
    assert "Macro F1" in ternary_text
    assert "Macro AUC" in ternary_text
    assert "Labels: [-1, 0, 1]" in ternary_text


def test_trading_report_counts_trades_and_uses_daily_sharpe():
    day, hour = datetime.datetime(2024, 1, 1), datetime.timedelta(hours=1)
    timestamps = [day, day + hour, day + 24 * hour, day + 25 * hour, day + 48 * hour, day + 49 * hour]
    table = predictions(
        [1] * 6,
        [1] * 6,
        [[0.1, 0.9]] * 6,
        [0, 1],
        source=[1.0, 1.0, 2.0, 0.0, -1.0, 4.0],  # daily sums: 2, 2, 3
        timestamps=timestamps,
    )

    report = evaluate.trading_report(evaluate.add_trading_signals(table))

    daily = np.array([2.0, 2.0, 3.0])
    assert report["num_long_trades"] == 6
    assert report["num_short_trades"] == 0
    assert report["total_pnl"] == pytest.approx(7.0)
    assert report["win_rate_long"] == pytest.approx(4 / 6)
    assert report["sharpe"] == pytest.approx(daily.mean() / daily.std(ddof=1) * np.sqrt(365))
    assert report["max_drawdown"] == pytest.approx(1.0)


def test_trading_report_text_groups_pnl():
    table = evaluate.add_trading_signals(predictions([1, 0], [1, 0], [[0.1, 0.9], [0.9, 0.1]], [0, 1]))

    text = evaluate.format_trading_report(table, evaluate.trading_report(table))

    assert "By hour of day" in text
    assert "Weekend vs weekday" in text


def test_plots_return_figures():
    table = evaluate.add_trading_signals(
        predictions([0, 1, 0, 1], [0, 1, 1, 1], [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]], [0, 1])
    )

    class Model:
        feature_importances_ = np.array([0.2, 0.5, 0.3])

    importances = evaluate.plot_feature_importances(Model(), ["wind", "solar", "load"], top_n=2)

    assert isinstance(evaluate.plot_roc(table), go.Figure)
    assert isinstance(evaluate.plot_cumulative_pnl(table), go.Figure)
    assert list(importances.data[0].x) == ["solar", "load"]


def test_report_shows_baselines():
    # actual: 1, 1, 1, 0 -> most common label is right 3/4 of the time,
    # "same as previous" is right 2 out of 3 times.
    table = predictions([1, 1, 1, 0], [1, 1, 1, 0], [[0.1, 0.9]] * 3 + [[0.9, 0.1]], [0, 1])

    text = evaluate.classification_report(table)

    assert "Always the most common label: 0.750" in text
    assert "Same label as the previous step: 0.667" in text


def test_previous_step_baseline_is_per_group():
    table = predictions([1, 0, 1, 0], [1, 0, 1, 0], [[0.1, 0.9], [0.9, 0.1]] * 2, [0, 1])
    table = table.with_columns(market=pl.Series(["A", "B", "A", "B"]))

    # Within each market the label never changes, across rows it always does.
    assert "previous step: 1.000" in evaluate.classification_report(table, "", ["market"])
    assert "previous step: 0.000" in evaluate.classification_report(table)


def test_trading_report_text_shows_all_24_hours():
    start = datetime.datetime(2024, 1, 1)
    hours = [start + datetime.timedelta(hours=h) for h in range(24)]
    table = evaluate.add_trading_signals(
        predictions([1] * 24, [1] * 24, [[0.1, 0.9]] * 24, [0, 1], timestamps=hours)
    )

    text = evaluate.format_trading_report(table, evaluate.trading_report(table))

    assert "…" not in text


def test_previous_label_baseline_looks_back_by_the_horizon():
    table = predictions([1, 0, 1, 0], [1, 0, 1, 0], [[0.1, 0.9], [0.9, 0.1]] * 2, [0, 1])

    assert "previous step: 1.000" in evaluate.classification_report(table, horizon=2)
    assert "previous step: 0.000" in evaluate.classification_report(table)
