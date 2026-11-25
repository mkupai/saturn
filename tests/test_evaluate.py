import datetime
import polars as pl

from saturn import evaluate


def predictions(actual, predicted, probabilities, labels):
    count = len(actual)
    start = datetime.datetime(2024, 1, 1)
    data = {
        "timestamp": [start + datetime.timedelta(hours=h) for h in range(count)],
        "actual": actual,
        "predicted": predicted,
        "fold": [0] * count,
    }
    for i, label in enumerate(labels):
        data[f"prob_{label}"] = [row[i] for row in probabilities]
    return pl.DataFrame(data)


def test_classification_report_binary_and_ternary():
    binary = predictions(
        [0, 1, 0, 1],
        [0, 1, 1, 1],
        [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]],
        [0, 1],
    )
    ternary = predictions(
        [-1, 0, 1, -1, 0, 1],
        [-1, 0, 1, 0, 0, 1],
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.4, 0.5, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
        ],
        [-1, 0, 1],
    )

    binary_text = evaluate.classification_report(binary, "LGBMClassifier")
    ternary_text = evaluate.classification_report(ternary)

    assert "LGBMClassifier" in binary_text
    assert "AUC: 1.000" in binary_text
    assert "Macro F1" in ternary_text
    assert "Macro AUC" in ternary_text
    assert "Labels: [-1, 0, 1]" in ternary_text


def test_report_shows_baselines():
    # actual: 1, 1, 1, 0 -> most common label is right 3/4 of the time,
    # "same as previous" is right 2 out of 3 times.
    table = predictions(
        [1, 1, 1, 0], [1, 1, 1, 0], [[0.1, 0.9]] * 3 + [[0.9, 0.1]], [0, 1]
    )

    text = evaluate.classification_report(table)

    assert "Always the most common label: 0.750" in text
    assert "Same label as the previous step: 0.667" in text


def test_previous_step_baseline_is_per_group():
    table = predictions(
        [1, 0, 1, 0], [1, 0, 1, 0], [[0.1, 0.9], [0.9, 0.1]] * 2, [0, 1]
    )
    table = table.with_columns(market=pl.Series(["A", "B", "A", "B"]))

    # Within each market the label never changes, across rows it always does.
    assert "previous step: 1.000" in evaluate.classification_report(
        table, "", ["market"]
    )
    assert "previous step: 0.000" in evaluate.classification_report(table)


def test_previous_label_baseline_looks_back_by_the_horizon():
    table = predictions(
        [1, 0, 1, 0], [1, 0, 1, 0], [[0.1, 0.9], [0.9, 0.1]] * 2, [0, 1]
    )

    assert "previous step: 1.000" in evaluate.classification_report(table, horizon=2)
    assert "previous step: 0.000" in evaluate.classification_report(table)
