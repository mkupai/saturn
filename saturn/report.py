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

# Callback to store fold data, that is then used for trading report
def store_fold_data(
    results_log,
    model,
    X_test,
    y_test,
    z_test,
    feature_names,
    *,
    prob_threshold=0.55,
):
    # Step 1: Predictions
    pred_class = model.predict(X_test)
    pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Step 2: Trade filter
    long_signal  = np.where(pred_proba > prob_threshold, 1, 0)
    short_signal = np.where(pred_proba < (1 - prob_threshold), -1, 0)
    
    # Step 3: Spread & returns
    spread = z_test["spread"].to_numpy()
    
    # Step 4: PnL
    long_pnl  = long_signal * spread
    short_pnl = short_signal * spread
    pnl       = long_pnl + short_pnl

    # Store in results_log
    results_log["date"].extend(z_test["date"].to_numpy())
    for name in (
        "hour",
        "year",
        "month",
        "quarter",
        "day_of_week",
        "day_of_month",
        "day_of_year",
        "week_of_year",
        "is_weekend",
        "is_holiday",
    ):
        results_log[name].extend(X_test[:, feature_names.index(name)])
    
    results_log["predictions"].extend(pred_class)
    results_log["actuals"].extend(y_test)
    results_log["probabilities"].extend(pred_proba)

    results_log["long_pnl"].extend(long_pnl)   
    results_log["short_pnl"].extend(short_pnl) 
    results_log["pnl"].extend(pnl)

    return None


# Callback to store ternary fold data for short, neutral, and long predictions
def store_fold_data_ternary(
    results_log,
    model,
    X_test,
    y_test,
    z_test,
    feature_names,
    *,
    prob_threshold=0.55,
):
    pred_class = model.predict(X_test)
    pred_proba = model.predict_proba(X_test)
    classes = np.asarray(model.classes_)

    unexpected_classes = [label for label in classes if label not in (-1, 0, 1)]
    if unexpected_classes:
        raise ValueError(
            f"Ternary predictions only support classes -1, 0, and 1; "
            f"received {unexpected_classes}."
        )

    short_proba = np.zeros(len(X_test))
    neutral_proba = np.zeros(len(X_test))
    long_proba = np.zeros(len(X_test))
    for index, label in enumerate(classes):
        if label == -1:
            short_proba = pred_proba[:, index]
        elif label == 0:
            neutral_proba = pred_proba[:, index]
        else:
            long_proba = pred_proba[:, index]

    long_signal = np.where(long_proba > prob_threshold, 1, 0)
    short_signal = np.where(short_proba > prob_threshold, -1, 0)
    spread = z_test["spread"].to_numpy()

    long_pnl = long_signal * spread
    short_pnl = short_signal * spread
    pnl = long_pnl + short_pnl

    results_log["date"].extend(z_test["date"].to_numpy())
    for name in (
        "hour",
        "year",
        "month",
        "quarter",
        "day_of_week",
        "day_of_month",
        "day_of_year",
        "week_of_year",
        "is_weekend",
        "is_holiday",
    ):
        results_log[name].extend(X_test[:, feature_names.index(name)])

    results_log["predictions"].extend(pred_class)
    results_log["actuals"].extend(y_test)
    results_log["short_probabilities"].extend(short_proba)
    results_log["neutral_probabilities"].extend(neutral_proba)
    results_log["long_probabilities"].extend(long_proba)

    results_log["long_pnl"].extend(long_pnl)
    results_log["short_pnl"].extend(short_pnl)
    results_log["pnl"].extend(pnl)

    return None


# Callback to store chain fold data, that is then used for trading report
def store_fold_data_chain(
    results_log,
    model,
    X_test,
    y_test,
    z_test,
    feature_names,
    *,
    prob_threshold=0.55,
):
    # Step 1: Predictions for both models in the chain
    pred_class = model.predict(X_test)
    pred_proba = model.predict_proba(X_test)
    
    # Step 2: Second trade filter
    long_signal  = np.where(pred_proba[:, 0] > prob_threshold, 1, 0)
    short_signal = np.where(pred_proba[:, 0] < (1 - prob_threshold), -1, 0)
    
    # Step 3: Spread & returns
    spread = z_test["spread"].to_numpy()
    
    # Step 4: PnL
    long_pnl  = long_signal * spread
    short_pnl = short_signal * spread
    pnl       = long_pnl + short_pnl

    # Store in results_log
    results_log["date"].extend(z_test["date"].to_numpy())
    for name in (
        "hour",
        "year",
        "month",
        "quarter",
        "day_of_week",
        "day_of_month",
        "day_of_year",
        "week_of_year",
        "is_weekend",
        "is_holiday",
    ):
        results_log[name].extend(X_test[:, feature_names.index(name)])
    
    # Store first and second stage predictions
    results_log["first_stage_pred"].extend(pred_class[:, 0])
    results_log["second_stage_pred"].extend(pred_class[:, 1])
    results_log["first_stage_proba"].extend(pred_proba[:, 0])
    results_log["second_stage_proba"].extend(pred_proba[:, 1])
    
    # Optional: store actuals separately for both stages
    results_log["first_stage_actual"].extend(y_test[:, 0])
    results_log["second_stage_actual"].extend(y_test[:, 1])
    
    results_log["long_pnl"].extend(long_pnl)   
    results_log["short_pnl"].extend(short_pnl) 
    results_log["pnl"].extend(pnl)

    return None

def make_trading_report(trading_stats: pd.DataFrame) -> dict:
    report = {}

    # Number of trades
    num_long  = np.count_nonzero(trading_stats["long_pnl"])
    num_short = np.count_nonzero(trading_stats["short_pnl"])
    num_total = num_long + num_short

    # Total PnL
    total_long  = trading_stats["long_pnl"].sum()
    total_short = trading_stats["short_pnl"].sum()
    total_pnl   = trading_stats["pnl"].sum()

    # Average PnL
    avg_long  = total_long / num_long if num_long > 0 else 0
    avg_short = total_short / num_short if num_short > 0 else 0
    avg_total = total_pnl / num_total if num_total > 0 else 0

    # Win rate
    win_long  = (trading_stats["long_pnl"] > 0).mean() if num_long > 0 else 0
    win_short = (trading_stats["short_pnl"] > 0).mean() if num_short > 0 else 0
    win_total = (trading_stats["pnl"] > 0).mean() if num_total > 0 else 0

    # Sharpe ratio
    # TODO: this is a simplified version, consider using daily returns
    pnl = trading_stats["pnl"]
    sharpe = pnl.mean() / pnl.std() * np.sqrt(365) if pnl.std() != 0 else np.nan

    # Max drawdown
    cum_pnl = pnl.cumsum()
    max_dd = (cum_pnl.cummax() - cum_pnl).max()

    report.update({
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
        "max_drawdown": max_dd,
    })
    
    return report

def print_trading_report(df_out: pd.DataFrame, report: dict):
    # Global summary
    print("="*40)
    print("         Trading Performance Report")
    print("="*40)
    print(f" Total trades:       {report['num_trades']:>6}")
    print(f"   Long trades:      {report['num_long_trades']:>6}")
    print(f"   Short trades:     {report['num_short_trades']:>6}")
    print("-"*40)
    print(f" Total PnL:        {report['total_pnl']:>10.2f}")
    print(f"   Long PnL:       {report['total_long_pnl']:>10.2f}")
    print(f"   Short PnL:      {report['total_short_pnl']:>10.2f}")
    print("-"*40)
    print(f" Avg PnL/trade:    {report['avg_pnl']:>10.2f}")
    print(f"   Long Avg:       {report['avg_long_pnl']:>10.2f}")
    print(f"   Short Avg:      {report['avg_short_pnl']:>10.2f}")
    print("-"*40)
    print(f" Win rate total:   {report['win_rate']*100:>9.2f}%")
    print(f"   Long win rate:  {report['win_rate_long']*100:>9.2f}%")
    print(f"   Short win rate: {report['win_rate_short']*100:>9.2f}%")
    print("-"*40)
    print(f" Sharpe ratio:     {report['sharpe']:>10.2f}")
    print(f" Max drawdown:     {report['max_drawdown']:>10.2f}")
    print("="*40)

    # Grouped summaries
    groupings = {
        "hour": "By Hour of Day",
        "day_of_week": "By Day of Week",
        "day_of_month": "By Day of Month",
        "month": "By Month",
        "quarter": "By Quarter",
        "is_weekend": "Weekend vs Weekday",
        "is_holiday": "Holiday vs Non-Holiday",
    }

    for col, title in groupings.items():
        print("="*40)
        print(f" {title} ")
        print("="*40)
        grouped = df_out.groupby(col)[["long_pnl","short_pnl","pnl"]].sum()
        print(grouped.to_string(float_format=lambda x: f"{x:,.2f}"))
        print("="*40)

def plot_cummulative_pnl(df_out: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_out["date"],
        y=df_out["long_pnl"].cumsum(),
        mode="lines",
        name="Long cumulative PnL",
        line=dict(color="blue", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=df_out["date"],
        y=df_out["short_pnl"].cumsum(),
        mode="lines",
        name="Short cumulative PnL",
        line=dict(color="Red", width=2)
    ))

    fig.update_layout(
        title="Cumulative Long and Short PnL Over Time",
        xaxis_title="Date",
        yaxis_title="Cumulative PnL",
        template="plotly_white"
    )

    fig.show()


class ClassificationReporter:
    """Build classification reports and plots from collected fold results."""

    def __init__(self, model, collector, feature_names):
        self.model = model
        self.collector = collector
        self.feature_names = feature_names

    def make_report(self, print_report=True, save_path=None):
        if isinstance(self.model, ClassifierChain):
            return self._make_chain_report(print_report, save_path)
        if "short_probabilities" in self.collector:
            return self._make_ternary_report(print_report, save_path)
        return self._make_binary_report(print_report, save_path)

    def _make_binary_report(self, print_report, save_path):
        y_pred = self.collector["predictions"]
        y_true = self.collector["actuals"]
        y_prob = self.collector["probabilities"]
        metrics = {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred),
            "LogLoss": log_loss(y_true, y_prob),
            "AUC": roc_auc_score(y_true, y_prob),
        }

        report = "=" * 40
        report += f"\nClassification Report for {type(self.model).__name__}:\n"
        for name, value in metrics.items():
            report += f"{name}: {value:.3f}\n"
        report += f"Confusion Matrix:\n{confusion_matrix(y_true, y_pred)}\n"
        report += "=" * 40
        self._save_report(report, print_report, save_path, "classification_report.txt")

    def _make_ternary_report(self, print_report, save_path):
        y_true = np.asarray(self.collector["actuals"])
        y_pred = np.asarray(self.collector["predictions"])
        y_prob = np.column_stack(
            (
                self.collector["short_probabilities"],
                self.collector["neutral_probabilities"],
                self.collector["long_probabilities"],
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
        report += f"\nTernary Classification Report for {type(self.model).__name__}:\n"
        for name, value in metrics.items():
            report += f"{name}: {value:.3f}\n"
        report += "Labels: short (-1), neutral (0), long (1)\n"
        report += (
            "Confusion Matrix:\n"
            f"{confusion_matrix(y_true, y_pred, labels=(-1, 0, 1))}\n"
        )
        report += "=" * 40
        self._save_report(
            report,
            print_report,
            save_path,
            "classification_report_ternary.txt",
        )

    def _make_chain_report(self, print_report, save_path):
        y_true_1 = np.asarray(self.collector["first_stage_actual"])
        y_pred_1 = np.asarray(self.collector["first_stage_pred"])
        y_prob_1 = np.asarray(self.collector["first_stage_proba"])
        y_true_2 = np.asarray(self.collector["second_stage_actual"])
        y_pred_2 = np.asarray(self.collector["second_stage_pred"])
        y_prob_2 = np.asarray(self.collector["second_stage_proba"])
        stage_1 = self._binary_metrics(y_true_1, y_pred_1, y_prob_1)
        stage_2 = self._binary_metrics(y_true_2, y_pred_2, y_prob_2)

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
        report += f"\nChain Classification Report for {type(self.model).__name__}:\n"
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
        self._save_report(
            report,
            print_report,
            save_path,
            "classification_report_chain.txt",
        )

    @staticmethod
    def _binary_metrics(y_true, y_pred, y_prob):
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
            "LogLoss": log_loss(y_true, y_prob),
            "AUC": roc_auc_score(y_true, y_prob),
        }

    @staticmethod
    def _save_report(report, print_report, save_path, default_path):
        if print_report:
            print(report)
        with open(save_path or default_path, "w") as file:
            file.write(report)

    def plot_roc_curve(self):
        if isinstance(self.model, ClassifierChain):
            return self._plot_chain_roc()
        if "short_probabilities" in self.collector:
            return self._plot_ternary_roc()
        return self._plot_binary_roc()

    def _plot_binary_roc(self):
        y_true = self.collector["actuals"]
        y_prob = self.collector["probabilities"]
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
        self._finish_roc_plot(fig, "Receiver Operating Characteristic (ROC) Curve")

    def _plot_chain_roc(self):
        fig = go.Figure()
        stages = (
            ("first_stage_actual", "first_stage_proba", "Stage 1", "darkorange"),
            ("second_stage_actual", "second_stage_proba", "Stage 2", "seagreen"),
        )
        for actual_key, probability_key, name, color in stages:
            actual = self.collector[actual_key]
            probability = self.collector[probability_key]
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
        self._finish_roc_plot(fig, "Chain ROC Curves")

    def _plot_ternary_roc(self):
        y_true = np.asarray(self.collector["actuals"])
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
            probability = self.collector[probability_key]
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
        self._finish_roc_plot(fig, "Ternary One-vs-Rest ROC Curves")

    @staticmethod
    def _finish_roc_plot(fig, title):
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

    def plot_feature_importances(self, top_n=None, sort=None):
        if isinstance(self.model, ClassifierChain):
            for stage, model in enumerate(self.model.estimators_, start=1):
                self._plot_feature_importance(model, stage, top_n, sort)
            return None
        self._plot_feature_importance(self.model, None, top_n, sort)

    def _plot_feature_importance(self, model, stage, top_n, sort):
        if not hasattr(model, "feature_importances_"):
            raise AttributeError(
                f"Model type '{type(model)}' does not expose feature_importances_."
            )
        importances = model.feature_importances_
        names = np.asarray(self.feature_names)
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
