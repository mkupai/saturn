import numpy as np


def _store_trading_results(results_log, metadata, long_signal, short_signal):
    required = {"timestamp", "target_source"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"metadata is missing required columns: {sorted(missing)!r}.")

    timestamp = metadata["timestamp"].to_numpy()
    target_source = metadata["target_source"].to_numpy()
    long_pnl = long_signal * target_source
    short_pnl = short_signal * target_source

    results_log["timestamp"].extend(timestamp)
    results_log["long_pnl"].extend(long_pnl)
    results_log["short_pnl"].extend(short_pnl)
    results_log["pnl"].extend(long_pnl + short_pnl)


def store_fold_data(
    results_log,
    model,
    features,
    target,
    metadata,
    *,
    prob_threshold=0.55,
):
    pred_class = model.predict(features)
    pred_proba = model.predict_proba(features)[:, 1]
    long_signal = np.where(pred_proba > prob_threshold, 1, 0)
    short_signal = np.where(pred_proba < (1 - prob_threshold), -1, 0)

    results_log["predictions"].extend(pred_class)
    results_log["actuals"].extend(target)
    results_log["probabilities"].extend(pred_proba)
    _store_trading_results(results_log, metadata, long_signal, short_signal)


def store_fold_data_ternary(
    results_log,
    model,
    features,
    target,
    metadata,
    *,
    prob_threshold=0.55,
):
    pred_class = model.predict(features)
    pred_proba = model.predict_proba(features)
    classes = np.asarray(model.classes_)
    unexpected_classes = [label for label in classes if label not in (-1, 0, 1)]
    if unexpected_classes:
        raise ValueError(
            f"Ternary predictions only support classes -1, 0, and 1; "
            f"received {unexpected_classes}."
        )

    short_proba = np.zeros(len(features))
    neutral_proba = np.zeros(len(features))
    long_proba = np.zeros(len(features))
    for index, label in enumerate(classes):
        if label == -1:
            short_proba = pred_proba[:, index]
        elif label == 0:
            neutral_proba = pred_proba[:, index]
        else:
            long_proba = pred_proba[:, index]

    long_signal = np.where(long_proba > prob_threshold, 1, 0)
    short_signal = np.where(short_proba > prob_threshold, -1, 0)

    results_log["predictions"].extend(pred_class)
    results_log["actuals"].extend(target)
    probabilities = np.column_stack((short_proba, neutral_proba, long_proba))
    results_log["probabilities"].extend(probabilities.tolist())
    _store_trading_results(results_log, metadata, long_signal, short_signal)


def store_fold_data_chain(
    results_log,
    model,
    features,
    target,
    metadata,
    *,
    prob_threshold=0.55,
):
    pred_class = model.predict(features)
    pred_proba = model.predict_proba(features)
    long_signal = np.where(pred_proba[:, 0] > prob_threshold, 1, 0)
    short_signal = np.where(pred_proba[:, 0] < (1 - prob_threshold), -1, 0)

    results_log["predictions"].extend(pred_class.tolist())
    results_log["actuals"].extend(target.tolist())
    results_log["probabilities"].extend(pred_proba.tolist())
    _store_trading_results(results_log, metadata, long_signal, short_signal)
