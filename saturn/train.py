"""Walk-forward training: fit on the past, predict the next block of time."""

import numpy as np
import polars as pl
from tqdm import tqdm

from .models import make_model


def time_splits(timestamps, n_splits, test_size, embargo=0):
    """Return walk-forward (train_rows, test_rows) pairs of row indices.

    The last n_splits * test_size distinct timestamps are cut into n_splits
    test blocks of test_size timestamps. A block holds every row at those
    timestamps (all groups), and training uses every row at least `embargo`
    timestamps before the block. So no timestamp is ever in both.
    """
    unique_times, time_rank = np.unique(np.asarray(timestamps), return_inverse=True)
    first_test = len(unique_times) - n_splits * test_size
    if first_test - embargo < 1:
        raise ValueError(
            f"Not enough timestamps ({len(unique_times)}) for {n_splits} folds of "
            f"{test_size} timestamps with an embargo of {embargo}."
        )

    splits = []
    for fold in range(n_splits):
        start = first_test + fold * test_size
        train_rows = np.flatnonzero(time_rank < start - embargo)
        test_rows = np.flatnonzero((time_rank >= start) & (time_rank < start + test_size))
        splits.append((train_rows, test_rows))
    return splits


def walk_forward(data, feature_names, config, show_progress=True):
    """Train a fresh model per fold (or every refit_every folds) and predict.

    Returns (predictions, last_model). `predictions` has one row per tested
    row: timestamp, group columns, source (the target source value), actual
    and predicted label, fold number, and one probability column per label, named
    prob_<label> and ordered from the lowest label to the highest.
    """
    schema, training = config.schema, config.training
    features = data.select(feature_names).to_numpy()
    labels = data[schema.target].to_numpy()
    all_labels = np.unique(labels)
    splits = time_splits(
        data[schema.timestamp].to_numpy(),
        training.n_splits,
        training.test_size,
        # A label looks `horizon` rows ahead: keep those rows out of training.
        max(training.embargo, config.target.horizon),
    )

    fold_predictions = []
    model = None
    for fold, (train_rows, test_rows) in enumerate(
        tqdm(splits, desc="Training folds", disable=not show_progress)
    ):
        # Retrain every `refit_every` folds; in between, the last model predicts.
        if fold % training.refit_every == 0:
            # Models want labels 0..K-1: encode the labels seen in this fold.
            fold_labels, encoded = np.unique(labels[train_rows], return_inverse=True)
            if len(fold_labels) < 2:
                raise ValueError(f"Fold {fold} trains on a single label: {fold_labels}.")
            model = make_model(config.model.name, len(fold_labels), config.model.parameters)
            model.fit(features[train_rows], encoded)

        # Probabilities for every label; a label missing from the fold gets 0.
        probabilities = np.zeros((len(test_rows), len(all_labels)))
        columns = np.searchsorted(all_labels, fold_labels)
        probabilities[:, columns] = model.predict_proba(features[test_rows])

        fold_predictions.append(
            data[test_rows]
            .select(
                pl.col(schema.timestamp).alias("timestamp"),
                *schema.group_columns,
                pl.col(schema.target_source).alias("source"),
                pl.col(schema.target).alias("actual"),
            )
            .with_columns(
                pl.Series("predicted", all_labels[probabilities.argmax(axis=1)]),
                pl.lit(fold).alias("fold"),
                *[
                    pl.Series(f"prob_{label}", probabilities[:, i])
                    for i, label in enumerate(all_labels)
                ],
            )
        )
    return pl.concat(fold_predictions), model
