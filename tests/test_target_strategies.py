import datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

from saturn.data import DataPreprocessor
from saturn.preprocessing import (
    BinaryTarget,
    ChainTarget,
    DataSchema,
    FixedThreshold,
    MeanThreshold,
    MedianThreshold,
    QuantileThreshold,
    TargetGenerator,
    TernaryTarget,
    ThresholdStrategy,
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
    ("generator", "target_type"),
    [
        (BinaryTarget(), "binary"),
        (TernaryTarget(), "ternary"),
    ],
)
def test_scalar_targets_match_the_characterized_pandas_output(generator, target_type):
    values = [-0.02, -0.01, 0.0, 0.01, 0.02]
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="h"),
            "spread": values,
        }
    )
    _, legacy_target, _ = DataPreprocessor(
        raw,
        holidays=[],
        use_time_features=False,
        use_periodic_features=False,
        target_type=target_type,
    ).preprocess()

    generated = _generate(values, generator)

    np.testing.assert_array_equal(generated["target"].to_numpy(), legacy_target)


@pytest.mark.parametrize(
    ("strategy", "threshold_type", "threshold_value"),
    [
        (MeanThreshold(), "mean", None),
        (MedianThreshold(), "median", None),
        (QuantileThreshold(0.25), "quantile", 0.25),
        (FixedThreshold(1.0), "custom", 1.0),
    ],
)
def test_chain_threshold_strategies_match_the_characterized_pandas_output(
    strategy,
    threshold_type,
    threshold_value,
):
    values = [-3.0, -1.0, 1.0, 7.0]
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="h"),
            "spread": values,
        }
    )
    _, legacy_target, _ = DataPreprocessor(
        raw,
        holidays=[],
        use_time_features=False,
        use_periodic_features=False,
        target_type="chain",
        threshold_type=threshold_type,
        threshold_value=threshold_value,
    ).preprocess()

    generated = _generate(values, ChainTarget(strategy))

    np.testing.assert_array_equal(
        generated.select("target_1", "target_2").to_numpy(),
        legacy_target.to_numpy(),
    )


def test_target_strategies_use_configured_schema_names():
    schema = DataSchema(
        timestamp="timestamp",
        target_source="price_delta",
        target="label",
    )
    scalar = BinaryTarget()
    chain = ChainTarget(FixedThreshold(0.5))

    assert isinstance(scalar, TargetGenerator)
    assert isinstance(chain.activation_threshold, ThresholdStrategy)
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
        lambda: FixedThreshold(float("inf")),
    ],
)
def test_target_strategies_reject_invalid_thresholds(factory):
    with pytest.raises((TypeError, ValueError)):
        factory()


def test_chain_target_rejects_an_invalid_threshold_strategy():
    with pytest.raises(TypeError, match="ThresholdStrategy"):
        ChainTarget(activation_threshold=object())
