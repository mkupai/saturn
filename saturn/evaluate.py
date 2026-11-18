"""Score the out-of-sample predictions made by walk_forward.

Everything here reads the `predictions` table: timestamp, source, actual,
predicted, fold and prob_<label> columns (lowest label first).
"""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from sklearn import metrics


def _probability_columns(predictions):
    return [column for column in predictions.columns if column.startswith("prob_")]


def _labels(predictions):
    return [int(column.removeprefix("prob_")) for column in _probability_columns(predictions)]


def add_trading_signals(predictions, threshold=0.55):
    """Add long/short signals and the PnL they earn on the source value.

    Go long (+1) when the highest label (up) has probability > threshold,
    short (-1) when the lowest label (down) does. PnL = signal * source.
    """
    down, up = _probability_columns(predictions)[0], _probability_columns(predictions)[-1]
    long_signal = (pl.col(up) > threshold).cast(pl.Int8)
    short_signal = -(pl.col(down) > threshold).cast(pl.Int8)
    return predictions.with_columns(
        long_signal=long_signal,
        short_signal=short_signal,
        long_pnl=long_signal * pl.col("source"),
        short_pnl=short_signal * pl.col("source"),
    ).with_columns(pnl=pl.col("long_pnl") + pl.col("short_pnl"))


def classification_report(predictions, model_name="", group_columns=(), horizon=0):
    """Classification metrics, baselines and confusion matrix, as text."""
    actual = predictions["actual"].to_numpy()
    predicted = predictions["predicted"].to_numpy()
    probabilities = predictions.select(_probability_columns(predictions)).to_numpy()
    labels = _labels(predictions)

    if len(labels) == 2:
        up = probabilities[:, 1]
        scores = {
            "Accuracy": metrics.accuracy_score(actual, predicted),
            "Precision": metrics.precision_score(actual, predicted, zero_division=0),
            "Recall": metrics.recall_score(actual, predicted, zero_division=0),
            "F1": metrics.f1_score(actual, predicted, zero_division=0),
            "LogLoss": metrics.log_loss(actual, up),
            "AUC": metrics.roc_auc_score(actual, up),
        }
    else:
        macro = {"average": "macro", "zero_division": 0}
        scores = {
            "Accuracy": metrics.accuracy_score(actual, predicted),
            "Macro Precision": metrics.precision_score(actual, predicted, **macro),
            "Macro Recall": metrics.recall_score(actual, predicted, **macro),
            "Macro F1": metrics.f1_score(actual, predicted, **macro),
            "LogLoss": metrics.log_loss(actual, probabilities, labels=labels),
        }
        if len(np.unique(actual)) == len(labels):
            scores["Macro AUC"] = metrics.roc_auc_score(
                actual, probabilities, labels=labels, multi_class="ovr"
            )

    # Two simple baselines the model's accuracy should beat.
    # The last label known at prediction time is `horizon` steps back.
    previous = pl.col("actual").shift(max(horizon, 1))
    if group_columns:
        previous = previous.over(group_columns)
    persistence = predictions.select(actual=pl.col("actual"), previous=previous)
    persistence = persistence.drop_nulls()
    most_common = predictions["actual"].mode()[0]
    baselines = {
        "Always the most common label": (predictions["actual"] == most_common).mean(),
        "Same label as the previous step": (
            persistence["actual"] == persistence["previous"]
        ).mean(),
    }

    lines = [f"Classification report {model_name}".strip()]
    lines += [f"{name}: {value:.3f}" for name, value in scores.items()]
    lines.append("Baseline accuracy:")
    lines += [f"  {name}: {value:.3f}" for name, value in baselines.items()]
    lines.append(f"Labels: {labels}")
    confusion = metrics.confusion_matrix(actual, predicted, labels=labels)
    lines.append(f"Confusion matrix (rows = actual):\n{confusion}")
    return "\n".join(lines)


def trading_report(predictions, periods_per_year=365):
    """Summary of the trading signals. Needs add_trading_signals first.

    The Sharpe ratio uses daily PnL (all rows of a day summed, including days
    without trades), annualised with periods_per_year (365, or 252).
    """
    long_pnl = predictions["long_pnl"].to_numpy()
    short_pnl = predictions["short_pnl"].to_numpy()
    pnl = predictions["pnl"].to_numpy()
    num_long = int((predictions["long_signal"] != 0).sum())
    num_short = int((predictions["short_signal"] != 0).sum())
    num_trades = num_long + num_short

    daily_pnl = (
        predictions.group_by(pl.col("timestamp").dt.date())
        .agg(pl.col("pnl").sum())["pnl"]
        .to_numpy()
    )
    daily_std = daily_pnl.std(ddof=1) if len(daily_pnl) > 1 else np.nan
    sharpe = np.nan
    if daily_std > 0:
        sharpe = daily_pnl.mean() / daily_std * np.sqrt(periods_per_year)

    cumulative = np.cumsum(pnl)
    max_drawdown = np.max(np.maximum.accumulate(cumulative) - cumulative)

    def share(count, total):
        return count / total if total else 0

    return {
        "num_trades": num_trades,
        "num_long_trades": num_long,
        "num_short_trades": num_short,
        "total_pnl": pnl.sum(),
        "total_long_pnl": long_pnl.sum(),
        "total_short_pnl": short_pnl.sum(),
        "avg_pnl": share(pnl.sum(), num_trades),
        "avg_long_pnl": share(long_pnl.sum(), num_long),
        "avg_short_pnl": share(short_pnl.sum(), num_short),
        "win_rate": share((pnl > 0).sum(), num_trades),
        "win_rate_long": share((long_pnl > 0).sum(), num_long),
        "win_rate_short": share((short_pnl > 0).sum(), num_short),
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
    }


def format_trading_report(predictions, report):
    """The trading summary, then PnL grouped by hour, weekday, month..., as text."""
    lines = ["Trading performance"]
    lines += [f"  {name:<18} {value:>12.2f}" for name, value in report.items()]

    ts = pl.col("timestamp")
    groupings = {
        "By hour of day": ts.dt.hour(),
        "By day of week (1 = Monday)": ts.dt.weekday(),
        "By day of month": ts.dt.day(),
        "By month": ts.dt.month(),
        "By quarter": ts.dt.quarter(),
        "Weekend vs weekday": ts.dt.weekday() >= 6,
    }
    for title, group in groupings.items():
        table = (
            predictions.group_by(group.alias("group"))
            .agg(pl.col("long_pnl", "short_pnl", "pnl").sum())
            .sort("group")
        )
        with pl.Config(tbl_rows=-1):  # print every row, not a shortened table
            lines += ["", title, str(table)]
    return "\n".join(lines)


def plot_roc(predictions):
    """ROC curve: one curve for binary, one per label (vs the rest) otherwise."""
    actual = predictions["actual"].to_numpy()
    labels = _labels(predictions)
    shown = labels[1:] if len(labels) == 2 else labels
    figure = go.Figure()
    for label in shown:
        is_label = actual == label
        if is_label.all() or not is_label.any():
            continue  # a ROC curve needs both outcomes
        probability = predictions[f"prob_{label}"].to_numpy()
        fpr, tpr, _ = metrics.roc_curve(is_label, probability)
        auc = metrics.roc_auc_score(is_label, probability)
        figure.add_scatter(x=fpr, y=tpr, name=f"label {label} (AUC = {auc:.2f})")
    figure.add_scatter(x=[0, 1], y=[0, 1], name="Random", line={"dash": "dash"})
    figure.update_layout(
        title="ROC curve",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        template="plotly_white",
    )
    return figure


def plot_feature_importances(model, feature_names, top_n=None):
    """Bar chart of the model's feature importances, largest first."""
    order = np.argsort(model.feature_importances_)[::-1][:top_n]
    figure = go.Figure(
        go.Bar(
            x=np.asarray(feature_names)[order],
            y=model.feature_importances_[order],
        )
    )
    figure.update_layout(title="Feature importances", template="plotly_white")
    return figure


def plot_cumulative_pnl(predictions):
    """Cumulative long and short PnL over time."""
    figure = go.Figure()
    for side in ("long", "short"):
        figure.add_scatter(
            x=predictions["timestamp"],
            y=predictions[f"{side}_pnl"].cum_sum(),
            name=f"{side.capitalize()} cumulative PnL",
        )
    figure.update_layout(title="Cumulative PnL", template="plotly_white")
    return figure
