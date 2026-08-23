from collections.abc import Callable
from typing import Protocol

import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from tqdm import tqdm

from .preprocessing import PreparedDataset
from .results import ResultsCollector


class SkLearnLikeModel(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        ...


class ClassifierModel:
    """Train a classifier over time-series folds."""

    def __init__(
        self,
        dataset: PreparedDataset,
        model: SkLearnLikeModel,
        split: TimeSeriesSplit,
        fold_callback: Callable,
        collector: ResultsCollector,
    ):
        if not isinstance(dataset, PreparedDataset):
            raise TypeError("dataset must be a PreparedDataset.")
        if not isinstance(collector, ResultsCollector):
            raise TypeError("collector must be a ResultsCollector.")

        self.X = dataset.features
        self.y = dataset.target
        self.z = dataset.metadata
        self.model = model
        self.split = split
        self.callback = fold_callback
        self.collector = collector

    def train(self, show_progress=True):
        splits = self.split.split(self.X)
        if show_progress:
            splits = tqdm(
                splits,
                desc="Training splits",
                total=self.split.n_splits,
            )

        for train_index, test_index in splits:
            X_train, X_test = self.X[train_index], self.X[test_index]
            y_train, y_test = self.y[train_index], self.y[test_index]

            self.model.fit(X_train, y_train)
            self.callback(
                self.collector,
                self.model,
                X_test,
                y_test,
                self.z[test_index],
            )

    def predict(self, X: np.ndarray):
        return self.model.predict(X)
