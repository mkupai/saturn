from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from tqdm import tqdm

from .preprocessing import PreparedDataset


class SkLearnLikeModel(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Fit any classifier on labels 0..K-1 and report the original labels.

    ``estimator_factory(n_classes)`` is called on every ``fit`` with the
    number of classes present in the training data, so it can choose a
    binary or multiclass objective. Labels such as ``-1/0/1`` are encoded
    before fitting and decoded on ``predict``; ``classes_`` and the columns
    of ``predict_proba`` follow the original labels in sorted order.
    """

    def __init__(self, estimator_factory: Callable[[int], object]):
        self.estimator_factory = estimator_factory

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes_, encoded = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError(
                "The training data must contain at least two classes; "
                f"received {self.classes_.tolist()}."
            )
        self.estimator_ = self.estimator_factory(len(self.classes_))
        self.estimator_.fit(X, encoded)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        encoded = np.asarray(self.estimator_.predict(X)).astype(int).ravel()
        return self.classes_[encoded]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.predict_proba(X)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.estimator_.feature_importances_
def time_splits(timestamps, n_splits, test_size, embargo=0):
    """Return walk-forward (train_index, test_index) pairs over unique timestamps.

    The last ``n_splits * test_size`` distinct timestamps are cut into
    ``n_splits`` consecutive test folds of ``test_size`` timestamps each; a
    fold contains every row (every group) at those timestamps. Training rows
    are all rows at least ``embargo`` timestamps before the fold starts, so
    with several groups the same timestamp never lands in train and test.
    """
    unique_times, position = np.unique(np.asarray(timestamps), return_inverse=True)
    first_test = len(unique_times) - n_splits * test_size
    if first_test - embargo < 1:
        raise ValueError(
            f"Not enough timestamps ({len(unique_times)}) for {n_splits} folds of "
            f"{test_size} timestamps with an embargo of {embargo}."
        )

    splits = []
    for fold in range(n_splits):
        start = first_test + fold * test_size
        train_index = np.flatnonzero(position < start - embargo)
        test_index = np.flatnonzero(
            (position >= start) & (position < start + test_size)
        )
        splits.append((train_index, test_index))
    return splits


class ClassifierModel:
    """Train a classifier over time-series folds."""

    def __init__(
        self,
        dataset: PreparedDataset,
        model: SkLearnLikeModel,
        splits: Sequence[tuple[np.ndarray, np.ndarray]],
        fold_callback: Callable,
        collector,
    ):
        if not isinstance(dataset, PreparedDataset):
            raise TypeError("dataset must be a PreparedDataset.")

        self.X = dataset.features
        self.y = dataset.target
        self.z = dataset.metadata
        self.model = model
        self.splits = splits
        self.callback = fold_callback
        self.collector = collector

    def train(self, show_progress=True):
        splits = self.splits
        if show_progress:
            splits = tqdm(
                splits,
                desc="Training splits",
                total=len(self.splits),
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
