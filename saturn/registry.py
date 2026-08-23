from sklearn.multioutput import ClassifierChain

from .postprocessing import (
    store_fold_data,
    store_fold_data_chain,
    store_fold_data_ternary,
)
from .preprocessing import (
    BinaryTarget,
    ChainTarget,
    DataSchema,
    MeanThreshold,
    TernaryTarget,
)


def _xgboost(parameters=None):
    from xgboost import XGBClassifier

    defaults = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "lambda": 0.8,
        "alpha": 0.4,
        "max_depth": 10,
        "max_delta_step": 1,
        "n_jobs": 4,
    }
    defaults.update(parameters or {})
    return XGBClassifier(**defaults)


def _lightgbm(parameters=None):
    from lightgbm import LGBMClassifier

    defaults = {
        "objective": "binary",
        "metric": "auc",
        "lambda_l1": 0.8,
        "lambda_l2": 0.4,
        "max_depth": 10,
        "n_jobs": 4,
        "verbosity": -1,
    }
    defaults.update(parameters or {})
    return LGBMClassifier(**defaults)


def _catboost(parameters=None):
    from catboost import CatBoostClassifier

    defaults = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "l2_leaf_reg": 3,
        "depth": 10,
        "boosting_type": "Plain",
        "leaf_estimation_iterations": 1,
        "thread_count": 4,
        "verbose": False,
    }
    defaults.update(parameters or {})
    return CatBoostClassifier(**defaults)


def _xgboost_chain(parameters=None):
    return ClassifierChain(estimator=_xgboost(parameters))


def _lightgbm_chain(parameters=None):
    return ClassifierChain(estimator=_lightgbm(parameters))


def _catboost_chain(parameters=None):
    return ClassifierChain(estimator=_catboost(parameters))


MODEL_REGISTRY = {
    "xgboost": (_xgboost, "binary"),
    "lightgbm": (_lightgbm, "binary"),
    "catboost": (_catboost, "binary"),
    "xgboost_chain": (_xgboost_chain, "chain"),
    "lightgbm_chain": (_lightgbm_chain, "chain"),
    "catboost_chain": (_catboost_chain, "chain"),
}


def _binary_target(data, schema, parameters=None):
    return BinaryTarget(**(parameters or {}))


def _ternary_target(data, schema, parameters=None):
    return TernaryTarget(**(parameters or {}))


def _chain_target(data, schema, parameters=None):
    parameters = dict(parameters or {})
    threshold = parameters.pop("activation_threshold", None)
    if threshold is None:
        threshold = MeanThreshold().calculate(data, schema.target_source)
    return ChainTarget(activation_threshold=threshold, **parameters)


TARGET_REGISTRY = {
    "binary": (_binary_target, store_fold_data),
    "ternary": (_ternary_target, store_fold_data_ternary),
    "chain": (_chain_target, store_fold_data_chain),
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
