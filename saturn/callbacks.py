import numpy as np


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
    pred_class = model.predict(X_test)
    pred_proba = model.predict_proba(X_test)[:, 1]
    long_signal = np.where(pred_proba > prob_threshold, 1, 0)
    short_signal = np.where(pred_proba < (1 - prob_threshold), -1, 0)
    spread = z_test["spread"].to_numpy()
    long_pnl = long_signal * spread
    short_pnl = short_signal * spread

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
    results_log["pnl"].extend(long_pnl + short_pnl)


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
    results_log["pnl"].extend(long_pnl + short_pnl)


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
    pred_class = model.predict(X_test)
    pred_proba = model.predict_proba(X_test)
    long_signal = np.where(pred_proba[:, 0] > prob_threshold, 1, 0)
    short_signal = np.where(pred_proba[:, 0] < (1 - prob_threshold), -1, 0)
    spread = z_test["spread"].to_numpy()
    long_pnl = long_signal * spread
    short_pnl = short_signal * spread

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

    results_log["first_stage_pred"].extend(pred_class[:, 0])
    results_log["second_stage_pred"].extend(pred_class[:, 1])
    results_log["first_stage_proba"].extend(pred_proba[:, 0])
    results_log["second_stage_proba"].extend(pred_proba[:, 1])
    results_log["first_stage_actual"].extend(y_test[:, 0])
    results_log["second_stage_actual"].extend(y_test[:, 1])
    results_log["long_pnl"].extend(long_pnl)
    results_log["short_pnl"].extend(short_pnl)
    results_log["pnl"].extend(long_pnl + short_pnl)
