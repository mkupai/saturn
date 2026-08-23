import argparse
from dataclasses import replace

import holidays
import polars as pl
from sklearn.model_selection import TimeSeriesSplit

from saturn import (
    ClassifierModel,
    make_classification_report,
    make_trading_report,
    plot_cummulative_pnl,
    plot_feature_importances,
    plot_roc_curve,
    print_trading_report,
)
from saturn.preprocessing import (
    CalendarFeatures,
    CyclicalTimeFeatures,
    DataSchema,
    LagFeatures,
    PreprocessingPipeline,
    RollingFeatures,
)
from saturn.registry import MODEL_REGISTRY, create_model, create_target, get_callback
from saturn.results import ResultsCollector


WINDOW_SIZES = (3, 6, 12, 24, 48, 96)
LAG_SIZES = (1, 2, 3, 6, 12, 24, 48, 96)


def load_data(data_path, timestamp_column):
    return pl.read_csv(data_path, try_parse_dates=True).with_columns(
        pl.col(timestamp_column).dt.replace_time_zone("UTC")
    )


def build_feature_generators(
    holiday_dates,
    use_time_features,
    use_periodic_features,
    use_rolling_features,
    use_lag_features,
    rolling_columns,
    lag_columns,
):
    generators = []
    if use_time_features:
        generators.append(CalendarFeatures(holiday_dates))
    if use_periodic_features:
        generators.append(CyclicalTimeFeatures())
    if use_rolling_features:
        generators.append(RollingFeatures(rolling_columns, WINDOW_SIZES))
    if use_lag_features:
        generators.append(LagFeatures(lag_columns, LAG_SIZES))
    return tuple(generators)


def prepare_dataset(
    data_path,
    target_type,
    use_time_features,
    use_periodic_features,
    use_rolling_features,
    use_lag_features,
    schema=None,
    rolling_columns=None,
    lag_columns=None,
):
    configured_schema = schema or DataSchema()
    raw_data = load_data(data_path, configured_schema.timestamp)
    if schema is None:
        base_features = tuple(
            column
            for column in raw_data.columns
            if column not in configured_schema.protected_columns
        )
        configured_schema = replace(configured_schema, base_features=base_features)

    holiday_dates = ()
    if use_time_features:
        years = raw_data[configured_schema.timestamp].dt.year()
        holiday_dates = tuple(
            holidays.country_holidays(
                "DE",
                years=range(years.min(), years.max() + 1),
            ).keys()
        )

    if use_rolling_features and rolling_columns is None:
        raise ValueError("rolling_columns must be provided when rolling is enabled.")
    if use_lag_features and lag_columns is None:
        raise ValueError("lag_columns must be provided when lags are enabled.")

    feature_generators = build_feature_generators(
        holiday_dates,
        use_time_features,
        use_periodic_features,
        use_rolling_features,
        use_lag_features,
        tuple(rolling_columns or ()),
        tuple(lag_columns or ()),
    )
    pipeline = PreprocessingPipeline(
        schema=configured_schema,
        feature_generators=feature_generators,
        target_generator=create_target(
            target_type,
            raw_data,
            configured_schema,
        ),
    )
    return pipeline.prepare(raw_data)


def report_results(model, dataset, collector, target_type):
    make_classification_report(model, collector, target_type)
    plot_roc_curve(collector, target_type)
    plot_feature_importances(model, dataset.feature_names)

    trading_report = make_trading_report(collector)
    print_trading_report(collector, trading_report)
    plot_cummulative_pnl(collector)


def main(
    data_path,
    model,
    use_time_features=True,
    use_lag_features=False,
    use_periodic_features=False,
    use_rolling_features=False,
    callback=None,
    target_type="binary",
    n_splits=365,
    test_size=96,
    schema=None,
    rolling_columns=None,
    lag_columns=None,
):
    dataset = prepare_dataset(
        data_path=data_path,
        target_type=target_type,
        use_time_features=use_time_features,
        use_periodic_features=use_periodic_features,
        use_rolling_features=use_rolling_features,
        use_lag_features=use_lag_features,
        schema=schema,
        rolling_columns=rolling_columns,
        lag_columns=lag_columns,
    )
    collector = ResultsCollector()
    trainer = ClassifierModel(
        dataset,
        model,
        TimeSeriesSplit(n_splits=n_splits, test_size=test_size),
        callback or get_callback(target_type),
        collector,
    )
    trainer.train()
    report_results(model, dataset, collector, target_type)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/data.csv")
    parser.add_argument(
        "--model_type",
        choices=tuple(MODEL_REGISTRY),
        default="lightgbm",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model, target_type = create_model(args.model_type)
    main(args.data_path, model, target_type=target_type)
