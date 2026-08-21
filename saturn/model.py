from collections import defaultdict
from collections.abc import Callable
from typing import Protocol

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                            recall_score, roc_auc_score, confusion_matrix, 
                            log_loss, roc_curve)
from sklearn.multioutput import ClassifierChain
from sklearn.model_selection import TimeSeriesSplit
from tqdm import tqdm

from .preprocessing import PreparedDataset


class SkLearnLikeModel(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        ...
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ...


class ClassifierModel:
    def __init__(
        self,
        dataset: PreparedDataset,
        model: SkLearnLikeModel,
        split: TimeSeriesSplit,
        fold_callback: Callable,
        collector: defaultdict,
    ):
        if not isinstance(dataset, PreparedDataset):
            raise TypeError("dataset must be a PreparedDataset.")

        self.X = dataset.features
        self.y = dataset.target
        self.z = dataset.metadata
        self.feature_names = dataset.feature_names

        self.model = model        
        self.split = split

        self.callback  = fold_callback
        self.collector = collector
    
    def train(self, show_progress=True):
        if show_progress is True:
            split = tqdm(
                self.split.split(self.X),
                desc="Training splits",
                total=self.split.n_splits,
            )
        else:
            split = self.split.split(self.X)

        # Train and evaluation loop for the model
        for train_index, test_index in split:
            # Split the data
            X_train, X_test = self.X[train_index], self.X[test_index]
            y_train, y_test = self.y[train_index], self.y[test_index]

            z_test = self.z[test_index]

            # Fit the model
            self.model.fit(X_train, y_train)

            # Evaluate the model
            self.callback(
                self.collector,
                self.model,
                X_test,
                y_test,
                z_test,
                self.feature_names,
            )

        return None

    def predict(self, X: np.ndarray):
        return self.model.predict(X)
    
    def _make_report_chain(self, print_report=True, save_path=None):
        y_true_1 = np.array(self.collector["first_stage_actual"])
        y_pred_1 = np.array(self.collector["first_stage_pred"])
        y_prob_1 = np.array(self.collector["first_stage_proba"])

        y_true_2 = np.array(self.collector["second_stage_actual"])
        y_pred_2 = np.array(self.collector["second_stage_pred"])
        y_prob_2 = np.array(self.collector["second_stage_proba"])

        metrics_stage1 = {
            "Accuracy": accuracy_score(y_true_1, y_pred_1),
            "Precision": precision_score(y_true_1, y_pred_1, zero_division=0),
            "Recall": recall_score(y_true_1, y_pred_1, zero_division=0),
            "F1": f1_score(y_true_1, y_pred_1, zero_division=0),
            "LogLoss": log_loss(y_true_1, y_prob_1),
            "AUC": roc_auc_score(y_true_1, y_prob_1),
        }
        conf1 = confusion_matrix(y_true_1, y_pred_1)

        metrics_stage2 = {
            "Accuracy": accuracy_score(y_true_2, y_pred_2),
            "Precision": precision_score(y_true_2, y_pred_2, zero_division=0),
            "Recall": recall_score(y_true_2, y_pred_2, zero_division=0),
            "F1": f1_score(y_true_2, y_pred_2, zero_division=0),
            "LogLoss": log_loss(y_true_2, y_prob_2),
            "AUC": roc_auc_score(y_true_2, y_prob_2),
        }
        conf2 = confusion_matrix(y_true_2, y_pred_2)

        mask_correct_stage1 = y_true_1 == y_pred_1
        if mask_correct_stage1.sum() > 0:
            cond_metrics_stage2 = {
                "Accuracy": accuracy_score(y_true_2[mask_correct_stage1], y_pred_2[mask_correct_stage1]),
                "F1": f1_score(y_true_2[mask_correct_stage1], y_pred_2[mask_correct_stage1], zero_division=0),
                "Precision": precision_score(y_true_2[mask_correct_stage1], y_pred_2[mask_correct_stage1], zero_division=0),
                "Recall": recall_score(y_true_2[mask_correct_stage1], y_pred_2[mask_correct_stage1], zero_division=0),
            }
        else:
            cond_metrics_stage2 = {"Accuracy": np.nan, "F1": np.nan, "Precision": np.nan, "Recall": np.nan}

        both_correct = np.logical_and(y_true_1 == y_pred_1, y_true_2 == y_pred_2)
        subset_acc = both_correct.mean()

        report = "=" * 50
        report += "\n"
        report += f"Chain Classification Report for {type(self.model).__name__}:\n"

        report += "=" * 50
        report += "\n"
        report += "Stage 1 (Spread big enough?):\n"
        report += "=" * 50
        report += "\n"
        for k, v in metrics_stage1.items():
            report += f"  {k}: {v:.3f}\n"
        report += f"  Confusion Matrix:\n{conf1}\n\n"
        
        report += "=" * 40
        report += "\n"
        report += "Stage 2 (Spread direction):\n"
        report += "=" * 40
        report += "\n"
        for k, v in metrics_stage2.items():
            report += f"  {k}: {v:.3f}\n"
        report += f"  Confusion Matrix:\n{conf2}\n"

        report += "=" * 40
        report += "\n"
        report += "Conditional Stage 2 (only if Stage 1 correct):\n"
        report += "=" * 40
        report += "\n"
        for k, v in cond_metrics_stage2.items():
            report += f"  {k}: {v:.3f}\n"

        report += f"Chain-level subset accuracy (both correct): {subset_acc:.3f}\n"
        report += "=" * 50
        report += "\n"
        
        if print_report:
            print(report)

        if save_path is None:
            save_path = "classification_report_chain.txt"

        with open(save_path, "w") as f:
            f.write(report)
        
    def _make_report_binary(self, print_report=True, save_path=None):
        y_pred = self.collector["predictions"]
        y_true = self.collector["actuals"]
        y_prob = self.collector["probabilities"]
        
        accuracy    = accuracy_score(y_true=y_true, y_pred=y_pred)
        f1          = f1_score(y_true=y_true, y_pred=y_pred)
        precision   = precision_score(y_true=y_true, y_pred=y_pred)
        recall      = recall_score(y_true=y_true, y_pred=y_pred)
        logloss     = log_loss(y_true=y_true, y_pred=y_prob)
        auc         = roc_auc_score(y_true=y_true, y_score=y_prob)
        conf_matrix = confusion_matrix(y_true=y_true, y_pred=y_pred)

        metrics = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall, 
            "F1": f1, 
            "logloss": logloss,
            "AUC score": auc
        }

        report = "=" * 40
        report += f"Classification Report for {self.model.__name__} model:\n"
        for name, value in metrics.items():
            report += f"{name}: {value:.2f}\n"

        report += f"confusion_matrix: {conf_matrix}\n" 
        report += "=" * 40

        if print_report:
            print(report)

        if save_path is None:
            save_path = "classification_report.txt"

        with open(save_path, "w") as f:
            f.write(report)

    def _make_report_ternary(self, print_report=True, save_path=None):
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
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),
            "Macro Recall": recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),
            "Macro F1": f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),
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
        conf_matrix = confusion_matrix(y_true, y_pred, labels=(-1, 0, 1))

        report = "=" * 40
        report += f"\nTernary Classification Report for {type(self.model).__name__}:\n"
        for name, value in metrics.items():
            report += f"{name}: {value:.3f}\n"
        report += "Labels: short (-1), neutral (0), long (1)\n"
        report += f"Confusion Matrix:\n{conf_matrix}\n"
        report += "=" * 40

        if print_report:
            print(report)

        if save_path is None:
            save_path = "classification_report_ternary.txt"

        with open(save_path, "w") as f:
            f.write(report)

    def make_report(self, print_report=True, save_path=None):
        if isinstance(self.model, ClassifierChain):
            return self._make_report_chain(print_report, save_path)
        elif "short_probabilities" in self.collector:
            return self._make_report_ternary(print_report, save_path)
        else:
            return self._make_report_binary(print_report, save_path)

    def _plot_roc_curve_binary(self):
        y_true = self.collector["actuals"]
        y_prob = self.collector["probabilities"]

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_score = roc_auc_score(y_true, y_prob)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, 
            y=tpr,
            mode="lines",
            name=f"ROC curve (AUC = {auc_score:.2f})",
            line=dict(color="darkorange", width=3)
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess",
            line=dict(color="navy", width=2, dash="dash")
        ))
        fig.update_layout(
            title="Receiver Operating Characteristic (ROC) Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            template="plotly_white",
            width=700,
            height=500
        )
        fig.show()

    def _plot_roc_curve_chain(self):
        fig = go.Figure()

        # First stage
        fpr1, tpr1, _ = roc_curve(self.collector["first_stage_actual"], self.collector["first_stage_proba"])
        auc1 = roc_auc_score(self.collector["first_stage_actual"], self.collector["first_stage_proba"])
        fig.add_trace(go.Scatter(
            x=fpr1, y=tpr1,
            mode="lines",
            name=f"Stage 1 ROC (AUC = {auc1:.2f})",
            line=dict(color="darkorange", width=3)
        ))

        # Second stage
        fpr2, tpr2, _ = roc_curve(self.collector["second_stage_actual"], self.collector["second_stage_proba"])
        auc2 = roc_auc_score(self.collector["second_stage_actual"], self.collector["second_stage_proba"])
        fig.add_trace(go.Scatter(
            x=fpr2, y=tpr2,
            mode="lines",
            name=f"Stage 2 ROC (AUC = {auc2:.2f})",
            line=dict(color="seagreen", width=3)
        ))

        # Diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            name="Random Guess",
            line=dict(color="navy", width=2, dash="dash")
        ))

        fig.update_layout(
            title="Chain ROC Curves",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            template="plotly_white",
            width=700,
            height=500
        )
        fig.show()

    def _plot_roc_curve_ternary(self):
        y_true = np.asarray(self.collector["actuals"])
        probabilities = (
            self.collector["short_probabilities"],
            self.collector["neutral_probabilities"],
            self.collector["long_probabilities"],
        )
        classes = (
            (-1, "Short", "firebrick"),
            (0, "Neutral", "darkorange"),
            (1, "Long", "seagreen"),
        )

        fig = go.Figure()
        for (label, name, color), probability in zip(classes, probabilities):
            class_target = (y_true == label).astype(int)
            if len(np.unique(class_target)) < 2:
                continue
            fpr, tpr, _ = roc_curve(class_target, probability)
            auc = roc_auc_score(class_target, probability)
            fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{name} ROC (AUC = {auc:.2f})",
                    line=dict(color=color, width=3),
                )
            )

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
            title="Ternary One-vs-Rest ROC Curves",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            template="plotly_white",
            width=700,
            height=500,
        )
        fig.show()

    def plot_roc_curve(self):
        if isinstance(self.model, ClassifierChain):
            return self._plot_roc_curve_chain()
        elif "short_probabilities" in self.collector:
            return self._plot_roc_curve_ternary()
        else:
            return self._plot_roc_curve_binary()

    def _plot_feature_importances_binary(self, top_n=None, sort=True):
        if not hasattr(self.model, "feature_importances_"):
            raise AttributeError(f"Model type '{type(self.model)}' does not expose feature_importances_.")
        importances = self.model.feature_importances_
        names = np.array(self.feature_names)

        if sort:
            idx = np.argsort(importances)[::-1]
            importances = importances[idx]
            names = names[idx]
        if top_n is not None:
            importances = importances[:top_n]
            names = names[:top_n]

        fig = go.Figure()
        fig.add_trace(go.Bar(x=names, y=importances, marker=dict(color="steelblue")))
        fig.update_layout(
            title="Feature Importances",
            xaxis=dict(title="Features", tickangle=45),
            yaxis=dict(title="Importance"),
            bargap=0.4,
            template="plotly_white"
        )
        fig.show()


    def _plot_feature_importances_chain(self, top_n=None, sort=True):
        idx = 1
        for stage_model in self.model.estimators_:
            if not hasattr(stage_model, "feature_importances_"):
                continue

            importances = stage_model.feature_importances_
            names = np.array(self.feature_names)

            if sort:
                idx = np.argsort(importances)[::-1]
                importances = importances[idx]
                names = names[idx]
            if top_n is not None:
                importances = importances[:top_n]
                names = names[:top_n]

            fig = go.Figure()
            fig.add_trace(go.Bar(x=names, y=importances, marker=dict(color="steelblue")))
            fig.update_layout(
                title=f"Feature Importances Stage – {idx}",
                xaxis=dict(title="Features", tickangle=45),
                yaxis=dict(title="Importance"),
                bargap=0.4,
                template="plotly_white"
            )
            fig.show()
            
            idx += 1

    def plot_feature_importances(self, top_n=None, sort=None):
        if isinstance(self.model, ClassifierChain):
            return self._plot_feature_importances_chain(top_n, sort)
        else:
            return self._plot_feature_importances_binary(top_n, sort)
