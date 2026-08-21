import argparse
from collections import defaultdict

import holidays
import pandas as pd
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


FEATURE_COLUMNS = ("solar", "wind", "load")
WINDOW_SIZES = (3, 6, 12, 24, 48, 96)
LAG_SIZES = (1, 2, 3, 6, 12, 24, 48, 96)


def load_data(data_path):
    return pl.read_csv(data_path, try_parse_dates=True).with_columns(
        pl.col("date").dt.replace_time_zone("UTC")
    )


def build_feature_generators(
    holiday_dates,
    use_time_features,
    use_periodic_features,
    use_rolling_features,
    use_lag_features,
):
    generators = []
    if use_time_features:
        generators.append(CalendarFeatures(holiday_dates))
    if use_periodic_features:
        generators.append(CyclicalTimeFeatures())
    if use_rolling_features:
        generators.append(RollingFeatures(FEATURE_COLUMNS, WINDOW_SIZES))
    if use_lag_features:
        generators.append(LagFeatures(FEATURE_COLUMNS, LAG_SIZES))
    return tuple(generators)


def prepare_dataset(
    data_path,
    target_type,
    use_time_features,
    use_periodic_features,
    use_rolling_features,
    use_lag_features,
):
    raw_data = load_data(data_path)
    years = raw_data["date"].dt.year()
    holiday_dates = tuple(
        holidays.country_holidays(
            "DE",
            years=range(years.min(), years.max() + 1),
        ).keys()
    )
    feature_generators = build_feature_generators(
        holiday_dates,
        use_time_features,
        use_periodic_features,
        use_rolling_features,
        use_lag_features,
    )
    base_features = tuple(
        column for column in raw_data.columns if column not in {"date", "spread"}
    )
    pipeline = PreprocessingPipeline(
        schema=DataSchema(base_features=base_features),
        feature_generators=feature_generators,
        target_generator=create_target(target_type, raw_data),
    )
    return pipeline.prepare(raw_data)


def report_results(model, dataset, results_log):
    results = pd.DataFrame(results_log)
    make_classification_report(model, results_log)
    plot_roc_curve(model, results_log)
    plot_feature_importances(model, dataset.feature_names)

    trading_report = make_trading_report(results)
    print_trading_report(results, trading_report)
    plot_cummulative_pnl(results)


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
):
    dataset = prepare_dataset(
        data_path,
        target_type,
        use_time_features,
        use_periodic_features,
        use_rolling_features,
        use_lag_features,
    )
    results_log = defaultdict(list)
    trainer = ClassifierModel(
        dataset,
        model,
        TimeSeriesSplit(n_splits=n_splits, test_size=test_size),
        callback or get_callback(target_type),
        results_log,
    )
    trainer.train()
    report_results(model, dataset, results_log)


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
