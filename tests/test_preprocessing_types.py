import numpy as np
import polars as pl
import pytest

from saturn.preprocessing import DataSchema, FeatureGenerator, PreparedDataset


def test_data_schema_resolves_defaults_and_round_trips_through_a_dictionary():
    schema = DataSchema(base_features=("wind", "solar"))

    assert schema.metadata_columns == ("date", "spread")
    assert schema.protected_columns == ("date", "spread", "target")
    assert schema.required_input_columns == ("date", "spread", "wind", "solar")
    assert DataSchema.from_dict(schema.to_dict()) == schema


def test_data_schema_accepts_config_style_lists_and_custom_column_names():
    schema = DataSchema(
        timestamp="timestamp",
        target_source="price_delta",
        target="label",
        metadata=["timestamp", "price_delta", "market"],
        base_features=["wind", "load"],
        entities=["market"],
    )

    assert schema.metadata_columns == ("timestamp", "price_delta", "market")
    assert schema.base_features == ("wind", "load")
    assert schema.entities == ("market",)
    assert schema.required_input_columns == (
        "timestamp",
        "price_delta",
        "market",
        "wind",
        "load",
    )


def test_data_schema_rejects_features_with_protected_roles():
    with pytest.raises(ValueError, match="protected columns"):
        DataSchema(base_features=("wind", "spread"))


def test_data_schema_reports_missing_and_duplicate_input_columns():
    schema = DataSchema(base_features=("wind", "solar"))

    with pytest.raises(ValueError, match=r"Missing required columns: \['solar'\]"):
        schema.validate_columns(["date", "spread", "wind"])

    with pytest.raises(ValueError, match=r"duplicate columns: \['spread'\]"):
        schema.validate_columns(["date", "spread", "spread"])

    polars_schema = pl.LazyFrame(
        schema={
            "date": pl.Datetime,
            "spread": pl.Float64,
            "wind": pl.Float64,
            "solar": pl.Float64,
        }
    ).collect_schema()
    schema.validate_columns(polars_schema)


def test_prepared_dataset_exposes_stable_feature_names_and_training_tuple():
    features = np.array([[1.0, 3.0], [2.0, 4.0]])
    target = np.array([0, 1])
    metadata = pl.DataFrame({"spread": [-1.0, 1.0]})

    dataset = PreparedDataset(
        features=features,
        target=target,
        metadata=metadata,
        feature_names=["wind", "load"],
    )

    assert dataset.feature_names == ("wind", "load")
    tuple_features, tuple_target, tuple_metadata = dataset.as_tuple()
    assert tuple_features is features
    assert tuple_target is target
    assert tuple_metadata is metadata


def test_prepared_dataset_requires_aligned_row_counts():
    features = np.array([[1.0], [2.0]])
    target = np.array([0, 1, 0])
    metadata = pl.DataFrame({"spread": [-1.0, 1.0]})

    with pytest.raises(ValueError, match="features and target must have the same number"):
        PreparedDataset(
            features=features,
            target=target,
            metadata=metadata,
            feature_names=("wind",),
        )


def test_prepared_dataset_requires_one_name_per_feature_column():
    with pytest.raises(ValueError, match="one name for each feature column"):
        PreparedDataset(
            features=np.ones((2, 2)),
            target=np.array([0, 1]),
            metadata=pl.DataFrame({"spread": [-1.0, 1.0]}),
            feature_names=("wind",),
        )


def test_feature_generator_protocol_supports_structural_components():
    class ConstantFeature:
        def required_columns(self, schema: DataSchema) -> tuple[str, ...]:
            return (schema.base_features[0],)

        def output_columns(self, schema: DataSchema) -> tuple[str, ...]:
            return ("constant",)

        def expressions(self, schema: DataSchema) -> tuple[pl.Expr, ...]:
            return (pl.lit(1).alias("constant"),)

    generator = ConstantFeature()
    result = (
        pl.DataFrame({"wind": [1.0, 2.0]})
        .lazy()
        .with_columns(generator.expressions(DataSchema(base_features=("wind",))))
        .collect()
    )

    assert isinstance(generator, FeatureGenerator)
    assert result["constant"].to_list() == [1, 1]
