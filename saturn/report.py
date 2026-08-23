import datetime

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.multioutput import ClassifierChain

from .results import ResultsCollector


def _validate_classification_results(collector: ResultsCollector):
    if not isinstance(collector, ResultsCollector):
        raise TypeError("collector must be a ResultsCollector.")
    row_count = len(collector.actuals)
    if row_count == 0:
        raise ValueError("Classification results are empty.")
    if len(collector.predictions) != row_count:
        raise ValueError("Actuals and predictions must have the same length.")
    if len(collector.probabilities) != row_count:
        raise ValueError("Actuals and probabilities must have the same length.")


def make_classification_report(
    model,
    collector: ResultsCollector,
    target_type,
    print_report=True,
    save_path=None,
):
    _validate_classification_results(collector)
    if target_type == "chain":
        report = _make_chain_report(model, collector)
        default_path = "classification_report_chain.txt"
    elif target_type == "ternary":
        report = _make_ternary_report(model, collector)
        default_path = "classification_report_ternary.txt"
    elif target_type == "binary":
        report = _make_binary_report(model, collector)
        default_path = "classification_report.txt"
    else:
        raise ValueError(f"Unsupported target type: {target_type}")

    if print_report:
        print(report)
    with open(save_path or default_path, "w") as file:
        file.write(report)


def _make_binary_report(model, collector):
    y_true = collector.actuals
    y_pred = collector.predictions
    y_prob = collector.probabilities
    metrics = _binary_metrics(y_true, y_pred, y_prob)

    report = "=" * 40
    report += f"\nClassification Report for {type(model).__name__}:\n"
    for name, value in metrics.items():
        report += f"{name}: {value:.3f}\n"
    report += f"Confusion Matrix:\n{confusion_matrix(y_true, y_pred)}\n"
    report += "=" * 40
    return report


def _make_ternary_report(model, collector):
    y_true = np.asarray(collector.actuals)
    y_pred = np.asarray(collector.predictions)
    y_prob = np.asarray(collector.probabilities)
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro Precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Macro Recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "LogLoss": log_loss(y_true, y_prob, labels=(-1, 0, 1)),
    }
    if len(np.unique(y_true)) == 3:
        metrics["Macro AUC"] = roc_auc_score(
            y_true,
            y_prob,
            labels=(-1, 0, 1),
            multi_class="ovr",
            average="macro",
        )

    report = "=" * 40
    report += f"\nTernary Classification Report for {type(model).__name__}:\n"
    for name, value in metrics.items():
        report += f"{name}: {value:.3f}\n"
    report += "Labels: short (-1), neutral (0), long (1)\n"
    report += (
        "Confusion Matrix:\n"
        f"{confusion_matrix(y_true, y_pred, labels=(-1, 0, 1))}\n"
    )
    report += "=" * 40
    return report


def _make_chain_report(model, collector):
    actuals = np.asarray(collector.actuals)
    predictions = np.asarray(collector.predictions)
    probabilities = np.asarray(collector.probabilities)
    y_true_1, y_true_2 = actuals[:, 0], actuals[:, 1]
    y_pred_1, y_pred_2 = predictions[:, 0], predictions[:, 1]
    y_prob_1, y_prob_2 = probabilities[:, 0], probabilities[:, 1]
    stage_1 = _binary_metrics(y_true_1, y_pred_1, y_prob_1)
    stage_2 = _binary_metrics(y_true_2, y_pred_2, y_prob_2)

    correct_stage_1 = y_true_1 == y_pred_1
    if correct_stage_1.any():
        conditional = {
            "Accuracy": accuracy_score(
                y_true_2[correct_stage_1], y_pred_2[correct_stage_1]
            ),
            "Precision": precision_score(
                y_true_2[correct_stage_1],
                y_pred_2[correct_stage_1],
                zero_division=0,
            ),
            "Recall": recall_score(
                y_true_2[correct_stage_1],
                y_pred_2[correct_stage_1],
                zero_division=0,
            ),
            "F1": f1_score(
                y_true_2[correct_stage_1],
                y_pred_2[correct_stage_1],
                zero_division=0,
            ),
        }
    else:
        conditional = dict.fromkeys(("Accuracy", "Precision", "Recall", "F1"), np.nan)

    subset_accuracy = np.logical_and(
        y_true_1 == y_pred_1,
        y_true_2 == y_pred_2,
    ).mean()
    report = "=" * 50
    report += f"\nChain Classification Report for {type(model).__name__}:\n"
    report += "=" * 50
    report += "\nStage 1 (Spread big enough?):\n"
    for name, value in stage_1.items():
        report += f"  {name}: {value:.3f}\n"
    report += f"  Confusion Matrix:\n{confusion_matrix(y_true_1, y_pred_1)}\n"
    report += "Stage 2 (Spread direction):\n"
    for name, value in stage_2.items():
        report += f"  {name}: {value:.3f}\n"
    report += f"  Confusion Matrix:\n{confusion_matrix(y_true_2, y_pred_2)}\n"
    report += "Conditional Stage 2 (only if Stage 1 correct):\n"
    for name, value in conditional.items():
        report += f"  {name}: {value:.3f}\n"
    report += f"Chain-level subset accuracy: {subset_accuracy:.3f}\n"
    report += "=" * 50
    return report


def _binary_metrics(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "LogLoss": log_loss(y_true, y_prob),
        "AUC": roc_auc_score(y_true, y_prob),
    }


def plot_roc_curve(collector: ResultsCollector, target_type):
    _validate_classification_results(collector)
    if target_type == "chain":
        fig = _chain_roc_plot(collector)
        title = "Chain ROC Curves"
    elif target_type == "ternary":
        fig = _ternary_roc_plot(collector)
        title = "Ternary One-vs-Rest ROC Curves"
    elif target_type == "binary":
        fig = _binary_roc_plot(collector)
        title = "Receiver Operating Characteristic (ROC) Curve"
    else:
        raise ValueError(f"Unsupported target type: {target_type}")

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess",
            line=dict(color="navy", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
        width=700,
        height=500,
    )
    fig.show()


def _binary_roc_plot(collector):
    y_true = collector.actuals
    y_prob = collector.probabilities
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"ROC curve (AUC = {auc:.2f})",
            line=dict(color="darkorange", width=3),
        )
    )
    return fig


def _chain_roc_plot(collector):
    fig = go.Figure()
    actuals = np.asarray(collector.actuals)
    probabilities = np.asarray(collector.probabilities)
    stages = (
        (0, "Stage 1", "darkorange"),
        (1, "Stage 2", "seagreen"),
    )
    for stage, name, color in stages:
        actual = actuals[:, stage]
        probability = probabilities[:, stage]
        fpr, tpr, _ = roc_curve(actual, probability)
        auc = roc_auc_score(actual, probability)
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{name} ROC (AUC = {auc:.2f})",
                line=dict(color=color, width=3),
            )
        )
    return fig


def _ternary_roc_plot(collector):
    y_true = np.asarray(collector.actuals)
    probabilities = np.asarray(collector.probabilities)
    classes = (
        (-1, 0, "Short", "firebrick"),
        (0, 1, "Neutral", "darkorange"),
        (1, 2, "Long", "seagreen"),
    )
    fig = go.Figure()
    for label, column, name, color in classes:
        actual = (y_true == label).astype(int)
        if len(np.unique(actual)) < 2:
            continue
        probability = probabilities[:, column]
        fpr, tpr, _ = roc_curve(actual, probability)
        auc = roc_auc_score(actual, probability)
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{name} ROC (AUC = {auc:.2f})",
                line=dict(color=color, width=3),
            )
        )
    return fig


def plot_feature_importances(model, feature_names, top_n=None, sort=None):
    if isinstance(model, ClassifierChain):
        for stage, stage_model in enumerate(model.estimators_, start=1):
            _plot_feature_importance(
                stage_model,
                feature_names,
                stage,
                top_n,
                sort,
            )
        return
    _plot_feature_importance(model, feature_names, None, top_n, sort)


def _plot_feature_importance(model, feature_names, stage, top_n, sort):
    if not hasattr(model, "feature_importances_"):
        raise AttributeError(
            f"Model type '{type(model)}' does not expose feature_importances_."
        )
    importances = model.feature_importances_
    names = np.asarray(feature_names)
    if sort:
        order = np.argsort(importances)[::-1]
        importances = importances[order]
        names = names[order]
    if top_n is not None:
        importances = importances[:top_n]
        names = names[:top_n]

    title = "Feature Importances"
    if stage is not None:
        title += f" Stage {stage}"
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=importances, marker=dict(color="steelblue")))
    fig.update_layout(
        title=title,
        xaxis=dict(title="Features", tickangle=45),
        yaxis=dict(title="Importance"),
        bargap=0.4,
        template="plotly_white",
    )
    fig.show()


def _trading_arrays(collector):
    if not isinstance(collector, ResultsCollector):
        raise TypeError("collector must be a ResultsCollector.")

    row_count = len(collector.timestamp)
    if row_count == 0:
        raise ValueError("Trading results are empty.")
    if any(
        len(values) != row_count
        for values in (
            collector.long_signal,
            collector.short_signal,
            collector.long_pnl,
            collector.short_pnl,
            collector.pnl,
        )
    ):
        raise ValueError("Trading result fields must have the same length.")

    return (
        np.asarray(collector.long_signal, dtype=np.int8),
        np.asarray(collector.short_signal, dtype=np.int8),
        np.asarray(collector.long_pnl, dtype=float),
        np.asarray(collector.short_pnl, dtype=float),
        np.asarray(collector.pnl, dtype=float),
    )


def make_trading_report(collector: ResultsCollector) -> dict:
    long_signal, short_signal, long_pnl, short_pnl, pnl = _trading_arrays(
        collector
    )
    num_long = np.count_nonzero(long_signal)
    num_short = np.count_nonzero(short_signal)
    num_total = num_long + num_short
    total_long = long_pnl.sum()
    total_short = short_pnl.sum()
    total_pnl = pnl.sum()
    avg_long = total_long / num_long if num_long > 0 else 0
    avg_short = total_short / num_short if num_short > 0 else 0
    avg_total = total_pnl / num_total if num_total > 0 else 0
    win_long = (
        np.count_nonzero(long_pnl > 0) / num_long
        if num_long > 0
        else 0
    )
    win_short = (
        np.count_nonzero(short_pnl > 0) / num_short
        if num_short > 0
        else 0
    )
    win_total = (
        np.count_nonzero(pnl > 0) / num_total
        if num_total > 0
        else 0
    )
    pnl_std = pnl.std(ddof=1) if len(pnl) > 1 else np.nan
    sharpe = pnl.mean() / pnl_std * np.sqrt(365) if pnl_std != 0 else np.nan
    cumulative_pnl = np.cumsum(pnl)
    max_drawdown = np.max(np.maximum.accumulate(cumulative_pnl) - cumulative_pnl)

    return {
        "num_trades": num_total,
        "num_long_trades": num_long,
        "num_short_trades": num_short,
        "total_pnl": total_pnl,
        "total_long_pnl": total_long,
        "total_short_pnl": total_short,
        "avg_pnl": avg_total,
        "avg_long_pnl": avg_long,
        "avg_short_pnl": avg_short,
        "win_rate": win_total,
        "win_rate_long": win_long,
        "win_rate_short": win_short,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
    }


def _as_datetime(value):
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[us]").astype(datetime.datetime)
    if isinstance(value, datetime.datetime):
        return value
    if isinstance(value, datetime.date):
        return datetime.datetime.combine(value, datetime.time())
    raise TypeError(f"Unsupported timestamp value: {value!r}.")


def _print_pnl_group(title, labels, long_pnl, short_pnl, pnl):
    print("=" * 40)
    print(f" {title} ")
    print("=" * 40)
    print(f"{'Group':>12} {'Long':>10} {'Short':>10} {'Total':>10}")
    labels = np.asarray(labels)
    for value in sorted(set(labels)):
        rows = labels == value
        print(
            f"{str(value):>12} "
            f"{long_pnl[rows].sum():>10.2f} "
            f"{short_pnl[rows].sum():>10.2f} "
            f"{pnl[rows].sum():>10.2f}"
        )
    print("=" * 40)


def print_trading_report(collector: ResultsCollector, report: dict):
    _, _, long_pnl, short_pnl, pnl = _trading_arrays(collector)
    print("=" * 40)
    print("         Trading Performance Report")
    print("=" * 40)
    print(f" Total trades:       {report['num_trades']:>6}")
    print(f"   Long trades:      {report['num_long_trades']:>6}")
    print(f"   Short trades:     {report['num_short_trades']:>6}")
    print("-" * 40)
    print(f" Total PnL:        {report['total_pnl']:>10.2f}")
    print(f"   Long PnL:       {report['total_long_pnl']:>10.2f}")
    print(f"   Short PnL:      {report['total_short_pnl']:>10.2f}")
    print("-" * 40)
    print(f" Avg PnL/trade:    {report['avg_pnl']:>10.2f}")
    print(f"   Long Avg:       {report['avg_long_pnl']:>10.2f}")
    print(f"   Short Avg:      {report['avg_short_pnl']:>10.2f}")
    print("-" * 40)
    print(f" Win rate total:   {report['win_rate'] * 100:>9.2f}%")
    print(f"   Long win rate:  {report['win_rate_long'] * 100:>9.2f}%")
    print(f"   Short win rate: {report['win_rate_short'] * 100:>9.2f}%")
    print("-" * 40)
    print(f" Sharpe ratio:     {report['sharpe']:>10.2f}")
    print(f" Max drawdown:     {report['max_drawdown']:>10.2f}")
    print("=" * 40)

    timestamps = [_as_datetime(value) for value in collector.timestamp]
    day_of_week = [value.weekday() for value in timestamps]
    month = [value.month for value in timestamps]
    groupings = (
        ("By Hour of Day", [value.hour for value in timestamps]),
        ("By Day of Week", day_of_week),
        ("By Day of Month", [value.day for value in timestamps]),
        ("By Month", month),
        ("By Quarter", [(value - 1) // 3 + 1 for value in month]),
        ("Weekend vs Weekday", [value >= 5 for value in day_of_week]),
    )
    for title, labels in groupings:
        _print_pnl_group(title, labels, long_pnl, short_pnl, pnl)


def plot_cummulative_pnl(collector: ResultsCollector):
    _, _, long_pnl, short_pnl, _ = _trading_arrays(collector)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=collector.timestamp,
            y=np.cumsum(long_pnl),
            mode="lines",
            name="Long cumulative PnL",
            line=dict(color="blue", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=collector.timestamp,
            y=np.cumsum(short_pnl),
            mode="lines",
            name="Short cumulative PnL",
            line=dict(color="red", width=2),
        )
    )
    fig.update_layout(
        title="Cumulative Long and Short PnL Over Time",
        xaxis_title="Date",
        yaxis_title="Cumulative PnL",
        template="plotly_white",
    )
    fig.show()
