from functools import partial

from .model import LabelEncodedClassifier
from .postprocessing import (
    store_fold_data,
    store_fold_data_ternary,
)
from .preprocessing import (
    BinaryTarget,
    DataSchema,
    TernaryTarget,
)


def _xgboost_estimator(parameters, n_classes):
    from xgboost import XGBClassifier

    defaults = {
        "lambda": 0.8,
        "alpha": 0.4,
        "max_depth": 10,
        "max_delta_step": 1,
        "n_jobs": 4,
    }
    if n_classes > 2:
        defaults.update(objective="multi:softprob", eval_metric="mlogloss")
    else:
        defaults.update(objective="binary:logistic", eval_metric="auc")
    defaults.update(parameters or {})
    return XGBClassifier(**defaults)


def _lightgbm_estimator(parameters, n_classes):
    from lightgbm import LGBMClassifier

    defaults = {
        "lambda_l1": 0.8,
        "lambda_l2": 0.4,
        "max_depth": 10,
        "n_jobs": 4,
        "verbosity": -1,
    }
    if n_classes > 2:
        defaults.update(objective="multiclass", metric="multi_logloss")
    else:
        defaults.update(objective="binary", metric="auc")
    defaults.update(parameters or {})
    return LGBMClassifier(**defaults)


def _catboost_estimator(parameters, n_classes):
    from catboost import CatBoostClassifier

    defaults = {
        "l2_leaf_reg": 3,
        "depth": 10,
        "boosting_type": "Plain",
        "leaf_estimation_iterations": 1,
        "thread_count": 4,
        "verbose": False,
    }
    if n_classes > 2:
        defaults.update(loss_function="MultiClass", eval_metric="MultiClass")
    else:
        defaults.update(loss_function="Logloss", eval_metric="AUC")
    defaults.update(parameters or {})
    return CatBoostClassifier(**defaults)


def _xgboost(parameters=None):
    return LabelEncodedClassifier(partial(_xgboost_estimator, parameters))


def _lightgbm(parameters=None):
    return LabelEncodedClassifier(partial(_lightgbm_estimator, parameters))


def _catboost(parameters=None):
    return LabelEncodedClassifier(partial(_catboost_estimator, parameters))


MODEL_REGISTRY = {
    "xgboost": (_xgboost, "binary"),
    "lightgbm": (_lightgbm, "binary"),
    "catboost": (_catboost, "binary"),
}


def _binary_target(data, schema, parameters=None):
    return BinaryTarget(**(parameters or {}))


def _ternary_target(data, schema, parameters=None):
    return TernaryTarget(**(parameters or {}))


TARGET_REGISTRY = {
    "binary": (_binary_target, store_fold_data),
    "ternary": (_ternary_target, store_fold_data_ternary),
}


def create_model(model_type, parameters=None):
    try:
        builder, target_type = MODEL_REGISTRY[model_type]
    except KeyError as error:
        raise ValueError(f"Unsupported model type: {model_type}") from error
    return builder(parameters), target_type


def get_callback(target_type):
    try:
        _, callback = TARGET_REGISTRY[target_type]
    except KeyError as error:
        raise ValueError(f"Unsupported target type: {target_type}") from error
    return callback


def create_target(target_type, data, schema, parameters=None):
    if not isinstance(schema, DataSchema):
        raise TypeError("schema must be a DataSchema.")
    try:
        builder, _ = TARGET_REGISTRY[target_type]
    except KeyError as error:
        raise ValueError(f"Unsupported target type: {target_type}") from error
    return builder(data, schema, parameters)
