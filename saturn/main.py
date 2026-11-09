import argparse

import holidays
import polars as pl

from .model import ClassifierModel, time_splits
from .postprocessing import (
    ResultsCollector,
    make_classification_report,
    make_trading_report,
    plot_cumulative_pnl,
    plot_feature_importances,
    plot_roc_curve,
    print_trading_report,
)
from .preprocessing import (
    CalendarFeatures,
    CyclicalTimeFeatures,
    DataSchema,
    FeaturesConfig,
    LagFeatures,
    PreprocessingPipeline,
    RollingFeatures,
    RunConfig,
    load_config,
)
from .registry import create_model, create_target, get_callback


def load_data(data_path, timestamp_column, timezone="UTC", group_columns=()):
    """Read the CSV and make the timestamp column timezone-aware.

    Timestamps without an offset are read as local times in ``timezone``.
    In the autumn daylight-saving change the repeated hour is resolved by
    order: the first occurrence is the earlier (summer-time) instant, the
    second the later one. Timestamps with an offset are converted to
    ``timezone``. Calendar features then follow the local clock.
    """
    data = pl.read_csv(data_path, try_parse_dates=True)
    timestamp = pl.col(timestamp_column)
    if data.schema[timestamp_column] == pl.Date:
        data = data.with_columns(timestamp.cast(pl.Datetime))
    if data.schema[timestamp_column].time_zone is not None:
        return data.with_columns(timestamp.dt.convert_time_zone(timezone))

    repeated = timestamp.cum_count().over([timestamp_column, *group_columns]) > 1
    ambiguous = pl.when(repeated).then(pl.lit("latest")).otherwise(pl.lit("earliest"))
    return data.with_columns(
        timestamp.dt.replace_time_zone(timezone, ambiguous=ambiguous)
    )


def build_feature_generators(config: FeaturesConfig, schema: DataSchema, raw_data):
    generators = []
    if config.calendar:
        holiday_dates = ()
        if config.holiday_country is not None:
            years = raw_data[schema.timestamp].dt.year()
            country_holidays = holidays.country_holidays(
                config.holiday_country,
                years=range(years.min(), years.max() + 1),
            ).keys()

            holiday_dates = tuple(country_holidays)

        generators.append(CalendarFeatures(holiday_dates))
    if config.cyclical:
        generators.append(CyclicalTimeFeatures())
    if schema.rolling_columns:
        generators.append(
            RollingFeatures(
                schema.rolling_columns,
                config.rolling_windows,
                config.rolling_statistics,
            )
        )
    if schema.lag_columns:
        generators.append(LagFeatures(schema.lag_columns, config.lags))
    return tuple(generators)


def prepare_dataset(config: RunConfig, target_type: str):
    schema = config.schema

    raw_data = load_data(
        config.data_path, schema.timestamp, config.timezone, schema.group_columns
    )

    feature_gen = build_feature_generators(config.features, schema, raw_data)

    target_gen = create_target(
        target_type,
        raw_data,
        schema,
        config.target.parameters,
    )

    pipeline = PreprocessingPipeline(
        schema=schema,
        feature_generators=feature_gen,
        target_generator=target_gen,
    )
    prepared_data = pipeline.prepare(raw_data)

    return prepared_data


def report_results(model, dataset, collector, target_type):
    make_classification_report(model, collector, target_type)
    plot_roc_curve(collector, target_type)
    plot_feature_importances(model, dataset.feature_names)

    trading_report = make_trading_report(collector)
    print_trading_report(collector, trading_report)
    plot_cumulative_pnl(collector)


def main(config: RunConfig):
    model, default_target_type = create_model(
        config.model.name,
        config.model.parameters,
    )

    target_type = config.target.name or default_target_type

    dataset = prepare_dataset(config, target_type)

    splits = time_splits(
        dataset.metadata["timestamp"].to_numpy(),
        n_splits=config.training.n_splits,
        test_size=config.training.test_size,
        embargo=config.training.embargo,
    )

    callback = get_callback(target_type)
    collector = ResultsCollector()

    trainer = ClassifierModel(
        dataset,
        model,
        splits,
        callback,
        collector,
    )
    trainer.train()

    report_results(model, dataset, collector, target_type)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(load_config(args.config))
