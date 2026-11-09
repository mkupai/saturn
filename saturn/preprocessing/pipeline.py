from dataclasses import dataclass, field

import polars as pl
import polars.selectors as cs

from .targets import BinaryTarget
from .types import (
    DataSchema,
    FeatureGenerator,
    PreparedDataset,
    TargetGenerator,
    _duplicates,
    _normalize_names,
    _unique,
)

FrameInput = pl.DataFrame | pl.LazyFrame


@dataclass(frozen=True, slots=True)
class PreprocessingPipeline:
    """Compose preprocessing components into one stateless lazy query plan."""

    schema: DataSchema
    feature_generators: tuple[FeatureGenerator, ...] = ()
    target_generator: TargetGenerator = field(default_factory=BinaryTarget)
    drop_incomplete_rows: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.schema, DataSchema):
            raise TypeError("schema must be a DataSchema.")

        if isinstance(self.feature_generators, (str, bytes)):
            raise TypeError("feature_generators must be a sequence of components.")
        generators = tuple(self.feature_generators)
        invalid_generators = [
            type(generator).__name__
            for generator in generators
            if not isinstance(generator, FeatureGenerator)
        ]
        if invalid_generators:
            raise TypeError(
                "feature_generators must implement FeatureGenerator: "
                f"{invalid_generators!r}."
            )
        if not isinstance(self.target_generator, TargetGenerator):
            raise TypeError("target_generator must implement TargetGenerator.")
        if not isinstance(self.drop_incomplete_rows, bool):
            raise TypeError("drop_incomplete_rows must be a boolean.")

        object.__setattr__(self, "feature_generators", generators)
        self._validate_output_names()

    @property
    def generated_feature_names(self) -> tuple[str, ...]:
        return tuple(
            name
            for generator in self.feature_generators
            for name in generator.output_columns(self.schema)
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (*self.schema.base_features, *self.generated_feature_names)

    @property
    def target_names(self) -> tuple[str, ...]:
        return tuple(self.target_generator.output_columns(self.schema))

    @property
    def output_columns(self) -> tuple[str, ...]:
        return (
            *self.feature_names,
            *self.target_names,
            *self.schema.metadata_columns,
        )

    @property
    def required_input_columns(self) -> tuple[str, ...]:
        component_requirements = (
            name
            for component in (*self.feature_generators, self.target_generator)
            for name in component.required_columns(self.schema)
        )
        return _unique((*self.schema.required_input_columns, *component_requirements))

    def build_plan(self, data: FrameInput) -> pl.LazyFrame:
        """Validate input and return an unexecuted preprocessing plan."""
        plan = self._as_lazy(data)
        input_columns = tuple(plan.collect_schema().names())
        self._validate_input_columns(input_columns)

        feature_expressions = tuple(
            expression
            for generator in self.feature_generators
            for expression in generator.expressions(self.schema)
        )
        target_expressions = self.target_generator.expressions(self.schema)
        plan = plan.with_columns((*feature_expressions, *target_expressions))

        if self.drop_incomplete_rows:
            completeness_columns = _unique(
                (*self.output_columns, *self.required_input_columns)
            )
            plan = (
                plan.select(completeness_columns)
                .drop_nulls()
                .drop_nans(subset=cs.float())
            )
        # Rows in time order (groups as tie-breaker), so row position follows
        # time for the walk-forward splits.
        return plan.select(self.output_columns).sort(
            [self.schema.timestamp, *self.schema.group_columns], maintain_order=True
        )

    def prepare(self, data: FrameInput) -> PreparedDataset:
        """Execute the plan once and assemble arrays for model training."""
        prepared = self.build_plan(data).collect()
        target_frame = prepared.select(self.target_names)
        if len(self.target_names) == 1:
            target = target_frame.to_series().to_numpy()
        else:
            target = target_frame.to_numpy()

        return PreparedDataset(
            features=prepared.select(self.feature_names).to_numpy(),
            target=target,
            metadata=prepared.select(
                pl.col(self.schema.timestamp).alias("timestamp"),
                pl.col(self.schema.target_source).alias("target_source"),
            ),
            feature_names=self.feature_names,
        )

    def _validate_output_names(self) -> None:
        generated = _normalize_names(
            self.generated_feature_names,
            "generated feature names",
        )
        target_names = _normalize_names(self.target_names, "target names")
        if not target_names:
            raise ValueError("The pipeline must produce at least one target.")
        feature_names = (*self.schema.base_features, *generated)
        if not feature_names:
            raise ValueError("The pipeline must produce at least one feature.")

        duplicate_features = _duplicates(feature_names)
        if duplicate_features:
            raise ValueError(
                "Feature columns must be unique; duplicate outputs: "
                f"{duplicate_features!r}."
            )

        protected_outputs = [
            name for name in generated if name in self.schema.protected_columns
        ]
        if protected_outputs:
            raise ValueError(
                "Generated features cannot replace protected columns: "
                f"{protected_outputs!r}."
            )

        target_conflicts = [
            name
            for name in target_names
            if name in feature_names or name in self.schema.metadata_columns
        ]
        if target_conflicts:
            raise ValueError(
                "Target columns conflict with feature or metadata columns: "
                f"{target_conflicts!r}."
            )

    def _validate_input_columns(self, input_columns: tuple[str, ...]) -> None:
        missing = [
            name for name in self.required_input_columns if name not in input_columns
        ]
        if missing:
            raise ValueError(
                "Missing required columns: "
                f"{missing!r}. Available columns: {list(input_columns)!r}."
            )

        created_columns = (*self.generated_feature_names, *self.target_names)
        existing_outputs = [name for name in created_columns if name in input_columns]
        if existing_outputs:
            raise ValueError(
                f"Generated columns already exist in the input: {existing_outputs!r}."
            )

    @staticmethod
    def _as_lazy(data: FrameInput) -> pl.LazyFrame:
        if isinstance(data, pl.LazyFrame):
            return data
        if isinstance(data, pl.DataFrame):
            return data.lazy()
        raise TypeError("data must be a Polars DataFrame or LazyFrame.")
