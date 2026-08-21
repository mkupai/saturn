import numpy as np
import pandas as pd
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


def make_classification_report(model, collector, print_report=True, save_path=None):
    if isinstance(model, ClassifierChain):
        report = _make_chain_report(model, collector)
        default_path = "classification_report_chain.txt"
    elif "short_probabilities" in collector:
        report = _make_ternary_report(model, collector)
        default_path = "classification_report_ternary.txt"
    else:
        report = _make_binary_report(model, collector)
        default_path = "classification_report.txt"

    if print_report:
        print(report)
    with open(save_path or default_path, "w") as file:
        file.write(report)


def _make_binary_report(model, collector):
    y_true = collector["actuals"]
    y_pred = collector["predictions"]
    y_prob = collector["probabilities"]
    metrics = _binary_metrics(y_true, y_pred, y_prob)

    report = "=" * 40
    report += f"\nClassification Report for {type(model).__name__}:\n"
    for name, value in metrics.items():
        report += f"{name}: {value:.3f}\n"
    report += f"Confusion Matrix:\n{confusion_matrix(y_true, y_pred)}\n"
    report += "=" * 40
    return report


def _make_ternary_report(model, collector):
    y_true = np.asarray(collector["actuals"])
    y_pred = np.asarray(collector["predictions"])
    y_prob = np.column_stack(
        (
            collector["short_probabilities"],
            collector["neutral_probabilities"],
            collector["long_probabilities"],
        )
    )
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
    y_true_1 = np.asarray(collector["first_stage_actual"])
    y_pred_1 = np.asarray(collector["first_stage_pred"])
    y_prob_1 = np.asarray(collector["first_stage_proba"])
    y_true_2 = np.asarray(collector["second_stage_actual"])
    y_pred_2 = np.asarray(collector["second_stage_pred"])
    y_prob_2 = np.asarray(collector["second_stage_proba"])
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


def plot_roc_curve(model, collector):
    if isinstance(model, ClassifierChain):
        fig = _chain_roc_plot(collector)
        title = "Chain ROC Curves"
    elif "short_probabilities" in collector:
        fig = _ternary_roc_plot(collector)
        title = "Ternary One-vs-Rest ROC Curves"
    else:
        fig = _binary_roc_plot(collector)
        title = "Receiver Operating Characteristic (ROC) Curve"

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
    y_true = collector["actuals"]
    y_prob = collector["probabilities"]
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
    stages = (
        ("first_stage_actual", "first_stage_proba", "Stage 1", "darkorange"),
        ("second_stage_actual", "second_stage_proba", "Stage 2", "seagreen"),
    )
    for actual_key, probability_key, name, color in stages:
        actual = collector[actual_key]
        probability = collector[probability_key]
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
    y_true = np.asarray(collector["actuals"])
    classes = (
        (-1, "short_probabilities", "Short", "firebrick"),
        (0, "neutral_probabilities", "Neutral", "darkorange"),
        (1, "long_probabilities", "Long", "seagreen"),
    )
    fig = go.Figure()
    for label, probability_key, name, color in classes:
        actual = (y_true == label).astype(int)
        if len(np.unique(actual)) < 2:
            continue
        probability = collector[probability_key]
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


def make_trading_report(trading_stats: pd.DataFrame) -> dict:
    num_long = np.count_nonzero(trading_stats["long_pnl"])
    num_short = np.count_nonzero(trading_stats["short_pnl"])
    num_total = num_long + num_short
    total_long = trading_stats["long_pnl"].sum()
    total_short = trading_stats["short_pnl"].sum()
    total_pnl = trading_stats["pnl"].sum()
    avg_long = total_long / num_long if num_long > 0 else 0
    avg_short = total_short / num_short if num_short > 0 else 0
    avg_total = total_pnl / num_total if num_total > 0 else 0
    win_long = (trading_stats["long_pnl"] > 0).mean() if num_long > 0 else 0
    win_short = (trading_stats["short_pnl"] > 0).mean() if num_short > 0 else 0
    win_total = (trading_stats["pnl"] > 0).mean() if num_total > 0 else 0
    pnl = trading_stats["pnl"]
    sharpe = pnl.mean() / pnl.std() * np.sqrt(365) if pnl.std() != 0 else np.nan
    cumulative_pnl = pnl.cumsum()
    max_drawdown = (cumulative_pnl.cummax() - cumulative_pnl).max()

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


def print_trading_report(df_out: pd.DataFrame, report: dict):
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

    groupings = {
        "hour": "By Hour of Day",
        "day_of_week": "By Day of Week",
        "day_of_month": "By Day of Month",
        "month": "By Month",
        "quarter": "By Quarter",
        "is_weekend": "Weekend vs Weekday",
        "is_holiday": "Holiday vs Non-Holiday",
    }
    for column, title in groupings.items():
        print("=" * 40)
        print(f" {title} ")
        print("=" * 40)
        grouped = df_out.groupby(column)[["long_pnl", "short_pnl", "pnl"]].sum()
        print(grouped.to_string(float_format=lambda value: f"{value:,.2f}"))
        print("=" * 40)


def plot_cummulative_pnl(df_out: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_out["date"],
            y=df_out["long_pnl"].cumsum(),
            mode="lines",
            name="Long cumulative PnL",
            line=dict(color="blue", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_out["date"],
            y=df_out["short_pnl"].cumsum(),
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
