import datetime

import numpy as np
import polars as pl
import pytest

from saturn.preprocessing import (
    BinaryTarget,
    ChainTarget,
    DataSchema,
    MeanThreshold,
    MedianThreshold,
    QuantileThreshold,
    TargetGenerator,
    TernaryTarget,
    ThresholdCalculator,
)


def _generate(values, generator, schema=DataSchema()):
    frame = pl.DataFrame(
        {
            schema.timestamp: [
                datetime.datetime(2024, 1, day) for day in range(1, len(values) + 1)
            ],
            schema.target_source: values,
        }
    )
    return frame.lazy().with_columns(generator.expressions(schema)).collect()


@pytest.mark.parametrize(
    ("generator", "expected"),
    [
        (BinaryTarget(), [0, 0, 0, 1, 1]),
        (TernaryTarget(), [-1, 0, 0, 0, 1]),
    ],
)
def test_scalar_targets_apply_the_expected_thresholds(generator, expected):
    values = [-0.02, -0.01, 0.0, 0.01, 0.02]
    generated = _generate(values, generator)

    np.testing.assert_array_equal(generated["target"].to_numpy(), expected)


@pytest.mark.parametrize(
    ("strategy", "threshold_value", "expected_activation"),
    [
        (MeanThreshold(), None, [0, 0, 0, 1]),
        (MedianThreshold(), None, [0, 0, 1, 1]),
        (QuantileThreshold(0.25), None, [0, 1, 1, 1]),
        (None, 1.0, [0, 0, 0, 1]),
    ],
)
def test_chain_threshold_strategies_create_the_expected_targets(
    strategy,
    threshold_value,
    expected_activation,
):
    values = [-3.0, -1.0, 1.0, 7.0]
    threshold = (
        threshold_value
        if strategy is None
        else strategy.calculate(pl.DataFrame({"spread": values}), "spread")
    )
    generated = _generate(values, ChainTarget(threshold))

    np.testing.assert_array_equal(
        generated.select("target_1", "target_2").to_numpy(),
        np.column_stack((expected_activation, [0, 0, 1, 1])),
    )


def test_target_strategies_use_configured_schema_names():
    schema = DataSchema(
        timestamp="timestamp",
        target_source="price_delta",
        target="label",
    )
    scalar = BinaryTarget()
    chain = ChainTarget(0.5)

    assert isinstance(scalar, TargetGenerator)
    assert isinstance(MeanThreshold(), ThresholdCalculator)
    assert scalar.required_columns(schema) == ("price_delta",)
    assert scalar.output_columns(schema) == ("label",)
    assert chain.output_columns(schema) == ("label_1", "label_2")

    generated = _generate([-1.0, 0.0, 1.0], chain, schema)
    assert generated["label_1"].to_list() == [0, 0, 1]
    assert generated["label_2"].to_list() == [0, 0, 1]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: BinaryTarget(float("nan")),
        lambda: TernaryTarget(0.01, -0.01),
        lambda: QuantileThreshold(-0.1),
        lambda: QuantileThreshold(1.1),
        lambda: ChainTarget(float("inf")),
    ],
)
def test_target_strategies_reject_invalid_thresholds(factory):
    with pytest.raises((TypeError, ValueError)):
        factory()


def test_threshold_calculator_rejects_an_empty_source():
    training = pl.DataFrame({"spread": [None, None]}, schema={"spread": pl.Float64})

    with pytest.raises(ValueError, match="without finite values"):
        MeanThreshold().calculate(training, "spread")
