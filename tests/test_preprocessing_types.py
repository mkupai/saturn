import numpy as np
import polars as pl
import pytest

from saturn.preprocessing import DataSchema, FeatureGenerator, PreparedDataset


def test_data_schema_resolves_default_column_roles():
    schema = DataSchema(base_features=("wind", "solar"))

    assert schema.metadata_columns == ("date", "spread")
    assert schema.protected_columns == ("date", "spread", "target")
    assert schema.required_input_columns == ("date", "spread", "wind", "solar")


def test_data_schema_accepts_config_style_lists_and_custom_column_names():
    schema = DataSchema(
        timestamp="timestamp",
        target_source="price_delta",
        target="label",
        base_features=["wind", "load"],
        group_columns=["market"],
    )

    assert schema.metadata_columns == ("timestamp", "price_delta", "market")
    assert schema.base_features == ("wind", "load")
    assert schema.group_columns == ("market",)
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


def test_data_schema_rejects_group_columns_with_column_roles():
    with pytest.raises(ValueError, match="group_columns cannot contain column roles"):
        DataSchema(group_columns=("target",))


@pytest.mark.parametrize("field_name", ["rolling_columns", "lag_columns"])
@pytest.mark.parametrize("column", ["date", "target", "market"])
def test_data_schema_rejects_role_columns_as_derived_feature_inputs(
    field_name, column
):
    with pytest.raises(ValueError, match=field_name):
        DataSchema(group_columns=("market",), **{field_name: (column,)})


def test_data_schema_allows_past_values_of_the_target_source():
    schema = DataSchema(rolling_columns=("spread",), lag_columns=("spread",))

    assert schema.rolling_columns == ("spread",)
    assert schema.lag_columns == ("spread",)


def test_prepared_dataset_exposes_stable_feature_names():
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


def test_prepared_dataset_requires_aligned_row_counts():
    features = np.array([[1.0], [2.0]])
    target = np.array([0, 1, 0])

    with pytest.raises(
        ValueError, match="features and target must have the same number"
    ):
        PreparedDataset(
            features=features,
            target=target,
            metadata=pl.DataFrame({"spread": [-1.0]}),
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


def test_prepared_dataset_rejects_empty_rows_and_columns():
    metadata = pl.DataFrame({"spread": []}, schema={"spread": pl.Float64})

    with pytest.raises(ValueError, match="at least one row"):
        PreparedDataset(
            features=np.empty((0, 1)),
            target=np.empty(0),
            metadata=metadata,
            feature_names=("wind",),
        )

    with pytest.raises(ValueError, match="features must contain at least one column"):
        PreparedDataset(
            features=np.empty((1, 0)),
            target=np.array([0]),
            metadata=pl.DataFrame({"spread": [1.0]}),
            feature_names=(),
        )

    with pytest.raises(ValueError, match="target must contain at least one column"):
        PreparedDataset(
            features=np.ones((1, 1)),
            target=np.empty((1, 0)),
            metadata=pl.DataFrame({"spread": [1.0]}),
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
