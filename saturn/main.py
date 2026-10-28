import argparse

import holidays
import polars as pl
from sklearn.model_selection import TimeSeriesSplit

from .model import ClassifierModel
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


def load_data(data_path, timestamp_column):
    return pl.read_csv(data_path, try_parse_dates=True).with_columns(
        pl.col(timestamp_column).dt.replace_time_zone("UTC")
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

    raw_data = load_data(config.data_path, schema.timestamp)
    
    feature_gen = build_feature_generators(
            config.features, 
            schema, 
            raw_data
        )
    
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
    
    ts_split = TimeSeriesSplit(
            n_splits=config.training.n_splits,
            test_size=config.training.test_size,
        )
    
    callback  = get_callback(target_type)
    collector = ResultsCollector()
    
    trainer = ClassifierModel(
        dataset,
        model,
        ts_split,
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
