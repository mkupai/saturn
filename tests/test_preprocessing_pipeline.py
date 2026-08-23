import datetime

import numpy as np
import polars as pl
import pytest

from saturn.preprocessing import (
    BinaryTarget,
    CalendarFeatures,
    ChainTarget,
    CyclicalTimeFeatures,
    DataSchema,
    LagFeatures,
    MeanThreshold,
    PreprocessingPipeline,
    RollingFeatures,
)


def test_pipeline_assembles_features_targets_and_metadata_end_to_end():
    timestamps = [
        datetime.datetime(2024, 1, 1, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 1, 1, 1, tzinfo=datetime.UTC),
        datetime.datetime(2024, 1, 2, 0, tzinfo=datetime.UTC),
        datetime.datetime(2024, 4, 1, 12, tzinfo=datetime.UTC),
    ]
    frame = pl.DataFrame(
        {
            "date": timestamps,
            "wind": [10.0, 20.0, 30.0, 40.0],
            "solar": [0.0, 1.0, 2.0, 3.0],
            "spread": [-2.0, 0.0, 2.0, 4.0],
        }
    )
    holidays = (datetime.date(2024, 1, 1),)
    pipeline = PreprocessingPipeline(
        schema=DataSchema(base_features=("wind", "solar")),
        feature_generators=(
            CalendarFeatures(holidays),
            CyclicalTimeFeatures(),
        ),
        target_generator=BinaryTarget(),
    )

    dataset = pipeline.prepare(frame)

    assert dataset.feature_names[:2] == ("wind", "solar")
    assert dataset.feature_names[2:] == (
        *CalendarFeatures().output_columns(pipeline.schema),
        *CyclicalTimeFeatures().output_columns(pipeline.schema),
    )
    np.testing.assert_array_equal(dataset.features[:, 0], [10.0, 20.0, 30.0, 40.0])
    np.testing.assert_array_equal(dataset.features[:, 1], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        dataset.features[:, dataset.feature_names.index("hour")],
        [0, 1, 0, 12],
    )
    np.testing.assert_array_equal(
        dataset.features[:, dataset.feature_names.index("is_holiday")],
        [1, 1, 0, 0],
    )
    np.testing.assert_allclose(
        dataset.features[:, dataset.feature_names.index("sin_hour")],
        [0.0, np.sin(np.pi / 12), 0.0, 0.0],
        atol=1e-12,
    )
    np.testing.assert_array_equal(dataset.target, [0, 0, 1, 1])
    assert dataset.metadata.to_dict(as_series=False) == {
        "timestamp": timestamps,
        "target_source": [-2.0, 0.0, 2.0, 4.0],
    }


def test_pipeline_composes_lag_and_rolling_features_in_one_plan():
    frame = pl.DataFrame(
        {
            "date": pl.datetime_range(
                datetime.datetime(2024, 1, 1),
                datetime.datetime(2024, 1, 1, 5),
                interval="1h",
                eager=True,
            ),
            "wind": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "spread": [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        }
    )
    pipeline = PreprocessingPipeline(
        schema=DataSchema(base_features=("wind",)),
        feature_generators=(
            LagFeatures(columns=("wind",), lags=(1,)),
            RollingFeatures(
                columns=("wind",),
                windows=(3,),
                statistics=("mean", "std"),
            ),
        ),
    )

    plan = pipeline.build_plan(frame.lazy())
    dataset = pipeline.prepare(frame.lazy())

    assert isinstance(plan, pl.LazyFrame)
    assert dataset.feature_names == (
        "wind",
        "wind_lag_1",
        "wind_rolling_mean_3",
        "wind_rolling_std_3",
    )
    np.testing.assert_allclose(
        dataset.features,
        [
            [3.0, 2.0, 2.0, 1.0],
            [4.0, 3.0, 3.0, 1.0],
            [5.0, 4.0, 4.0, 1.0],
            [6.0, 5.0, 5.0, 1.0],
        ],
    )
    np.testing.assert_array_equal(dataset.target, [0, 1, 0, 1])


def test_pipeline_assembles_a_two_dimensional_chain_target():
    frame = pl.DataFrame(
        {
            "date": pl.date_range(
                datetime.date(2024, 1, 1),
                datetime.date(2024, 1, 4),
                eager=True,
            ),
            "wind": [1.0, 2.0, 3.0, 4.0],
            "spread": [-3.0, -1.0, 1.0, 7.0],
        }
    )
    threshold = MeanThreshold().calculate(frame, "spread")
    pipeline = PreprocessingPipeline(
        schema=DataSchema(base_features=("wind",)),
        target_generator=ChainTarget(threshold),
    )

    dataset = pipeline.prepare(frame)

    assert dataset.target.shape == (4, 2)
    np.testing.assert_array_equal(
        dataset.target,
        [[0, 0], [0, 0], [0, 1], [1, 1]],
    )


def test_chain_threshold_is_calculated_only_from_training_rows():
    schema = DataSchema(base_features=("wind",))
    training = pl.DataFrame(
        {
            "date": [
                datetime.datetime(2024, 1, 1),
                datetime.datetime(2024, 1, 2),
            ],
            "wind": [1.0, 2.0],
            "spread": [-1.0, 1.0],
        }
    )
    validation = pl.DataFrame(
        {
            "date": [
                datetime.datetime(2024, 1, 3),
                datetime.datetime(2024, 1, 4),
            ],
            "wind": [3.0, 4.0],
            "spread": [2.0, 100.0],
        }
    )
    threshold = MeanThreshold().calculate(training, "spread")
    pipeline = PreprocessingPipeline(
        schema=schema,
        target_generator=ChainTarget(threshold),
    )

    validation_dataset = pipeline.prepare(validation)

    assert pipeline.target_generator.activation_threshold == 0.0
    np.testing.assert_array_equal(
        validation_dataset.target,
        [[1, 1], [1, 1]],
    )


def test_pipeline_ignores_extra_columns_and_their_missing_values():
    frame = pl.DataFrame(
        {
            "timestamp": [
                datetime.datetime(2024, 1, 1),
                datetime.datetime(2024, 1, 2),
                datetime.datetime(2024, 1, 3),
            ],
            "temperature": [3.0, 4.0, float("nan")],
            "price_delta": [-1.0, 1.0, 1.0],
            "unused": [None, "present", "present"],
        }
    )
    pipeline = PreprocessingPipeline(
        schema=DataSchema(
            timestamp="timestamp",
            target_source="price_delta",
            target="label",
            base_features=("temperature",),
        )
    )

    dataset = pipeline.prepare(frame)

    assert dataset.features.shape == (2, 1)
    assert dataset.feature_names == ("temperature",)
    np.testing.assert_array_equal(dataset.target, [0, 1])
    assert dataset.metadata.columns == ["timestamp", "target_source"]


def test_pipeline_reports_columns_required_by_components():
    pipeline = PreprocessingPipeline(
        schema=DataSchema(base_features=("wind",)),
        feature_generators=(LagFeatures(columns=("load",), lags=(1,)),),
    )
    frame = pl.DataFrame(
        {
            "date": [datetime.datetime(2024, 1, 1)],
            "wind": [1.0],
            "spread": [1.0],
        }
    )

    assert pipeline.required_input_columns == ("date", "spread", "wind", "load")
    with pytest.raises(ValueError, match=r"Missing required columns: \['load'\]"):
        pipeline.build_plan(frame)


def test_pipeline_rejects_generated_columns_already_present_in_input():
    pipeline = PreprocessingPipeline(
        schema=DataSchema(base_features=("wind",)),
        feature_generators=(CalendarFeatures(),),
    )
    frame = pl.DataFrame(
        {
            "date": [datetime.datetime(2024, 1, 1)],
            "wind": [1.0],
            "spread": [1.0],
            "hour": [99],
        }
    )

    with pytest.raises(ValueError, match=r"already exist.*\['hour'\]"):
        pipeline.build_plan(frame)


def test_pipeline_rejects_duplicate_generator_outputs():
    with pytest.raises(ValueError, match="duplicate"):
        PreprocessingPipeline(
            schema=DataSchema(base_features=("wind",)),
            feature_generators=(CalendarFeatures(), CalendarFeatures()),
        )


def test_pipeline_accepts_only_polars_inputs():
    pipeline = PreprocessingPipeline(
        schema=DataSchema(base_features=("wind",)),
    )

    with pytest.raises(TypeError, match="Polars DataFrame or LazyFrame"):
        pipeline.build_plan({})
