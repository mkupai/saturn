import argparse
from collections import defaultdict

import holidays
import pandas as pd
import polars as pl
from sklearn.model_selection import TimeSeriesSplit

from saturn import (ClassificationReporter,
                    ClassifierModel,
                    store_fold_data, 
                    store_fold_data_chain, 
                    store_fold_data_ternary,
                    make_trading_report, 
                    print_trading_report, 
                    plot_cummulative_pnl)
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
    TernaryTarget,
)


def main(data_path: str,
         model,
         use_time_features=True,
         use_lag_features=False,
         use_periodic_features=False,
         use_rolling_features=False,
         callback=None,
         target_type="binary"):

    if target_type not in {"binary", "ternary", "chain"}:
        raise ValueError(f"Unsupported target type: {target_type}")

    if callback is None:
        if target_type == "chain":
            callback = store_fold_data_chain
        elif target_type == "ternary":
            callback = store_fold_data_ternary
        else:
            callback = store_fold_data

    if use_rolling_features is True:
        rolling_columns = ["solar", "wind", "load"]
        window_sizes    = [3, 6, 12, 24, 48, 96]
    else:
        rolling_columns = None
        window_sizes    = None

    if use_lag_features is True:
        lag_columns = ["solar", "wind", "load"]
        lag_sizes   = [1, 2, 3, 6, 12, 24, 48, 96]
    else:
        lag_columns = None
        lag_sizes   = None

    raw_data = pl.read_csv(data_path, try_parse_dates=True).with_columns(
        pl.col("date").dt.replace_time_zone("UTC")
    )
    years = raw_data["date"].dt.year()
    de_holidays = holidays.country_holidays(
        "DE",
        years=range(years.min(), years.max() + 1),
    )
    generators = []
    if use_time_features:
        generators.append(CalendarFeatures(tuple(de_holidays.keys())))
    if use_periodic_features:
        generators.append(CyclicalTimeFeatures())
    if use_rolling_features:
        generators.append(
            RollingFeatures(
                columns=tuple(rolling_columns),
                windows=tuple(window_sizes),
            )
        )
    if use_lag_features:
        generators.append(
            LagFeatures(
                columns=tuple(lag_columns),
                lags=tuple(lag_sizes),
            )
        )

    base_features = tuple(
        column
        for column in raw_data.columns
        if column not in {"date", "spread"}
    )
    if target_type == "chain":
        threshold = MeanThreshold().calculate(raw_data, "spread")
        target_generator = ChainTarget(threshold)
    elif target_type == "ternary":
        target_generator = TernaryTarget()
    else:
        target_generator = BinaryTarget()

    dataset = PreprocessingPipeline(
        schema=DataSchema(base_features=base_features),
        feature_generators=tuple(generators),
        target_generator=target_generator,
    ).prepare(raw_data)

    results_log = defaultdict(list)

    ts_split = TimeSeriesSplit(n_splits=365, test_size=96)

    spread_model = ClassifierModel(
        dataset,
        model,
        ts_split,
        callback,
        results_log,
    )
    spread_model.train()

    df_out = pd.DataFrame(results_log)
    classification_reporter = ClassificationReporter(
        model,
        results_log,
        dataset.feature_names,
    )
    
    # Classifier report and plots
    classification_reporter.make_report()
    classification_reporter.plot_roc_curve()
    classification_reporter.plot_feature_importances()

    # Trading report and plots
    report = make_trading_report(df_out)
    print_trading_report(df_out, report)
    plot_cummulative_pnl(df_out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--data_path", type=str, default="data/data.csv")
    parser.add_argument("--model_type", type=str, choices=["xgboost", 
                                                           "lightgbm", 
                                                           "catboost", 
                                                           "xgboost_chain", 
                                                           "lightgbm_chain", 
                                                           "catboost_chain"], 
                                                           default="lightgbm")
    
    args = parser.parse_args()

    data_path = args.data_path
    model_type = args.model_type
    model_type = "xgboost_chain"
    if model_type == "xgboost":
       from xgboost import XGBClassifier
       model_params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "lambda": 0.8,
            "alpha": 0.4,
            "max_depth": 10,
            "max_delta_step": 1,
            "n_jobs": 4
        }
       
       model = XGBClassifier(**model_params)

       callback = store_fold_data
       target_type = "binary"

    elif model_type == "lightgbm":
        from lightgbm import LGBMClassifier
        model_params = {
            "objective": "binary",
            "metric": "auc",
            "lambda_l1": 0.8,
            "lambda_l2": 0.4,
            "max_depth": 10,
            "n_jobs": 4,
            "verbosity": -1
        }

        model = LGBMClassifier(**model_params)

        callback = store_fold_data
        target_type = "binary"

    elif model_type == "catboost":  
        from catboost import CatBoostClassifier
        model_params = {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "l2_leaf_reg": 3,
            "depth": 10,
            "boosting_type": "Plain",
            "leaf_estimation_iterations": 1,
            "thread_count": 4,
            "verbose": False
        }

        model = CatBoostClassifier(**model_params)

        callback = store_fold_data
        target_type = "binary"

    elif model_type == "xgboost_chain":
       from xgboost import XGBClassifier
       from sklearn.multioutput import ClassifierChain

       model_params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "lambda": 0.8,
            "alpha": 0.4,
            "max_depth": 10,
            "max_delta_step": 1,
            "n_jobs": 4
        }
       
       base_model = XGBClassifier(**model_params)
       model      = ClassifierChain(estimator=base_model)

       callback = store_fold_data_chain
       target_type = "chain"
       
    elif model_type == "catboost_chain":
        from catboost import CatBoostClassifier
        from sklearn.multioutput import ClassifierChain

        model_params = {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "l2_leaf_reg": 3,
            "depth": 10,
            "boosting_type": "Plain",
            "leaf_estimation_iterations": 1,
            "thread_count": 4,
            "verbose": False
        }

        base_model = CatBoostClassifier(**model_params)
        model      = ClassifierChain(estimator=base_model)

        callback = store_fold_data_chain
        target_type = "chain"

    elif model_type == "ligthgbm_chain":
        from lightgbm import LGBMClassifier
        from sklearn.multioutput import ClassifierChain

        model_params = {
            "objective": "binary",
            "metric": "auc",
            "lambda_l1": 0.8,
            "lambda_l2": 0.4,
            "max_depth": 10,
            "n_jobs": 4,
            "verbosity": -1
        }

        base_model = LGBMClassifier(**model_params)
        model      = ClassifierChain(estimator=base_model)

        callback = store_fold_data_chain
        target_type = "chain"
    else:
        raise ValueError(f"Unsupported model type")

    main(data_path=data_path, model=model, callback=callback, target_type=target_type)
