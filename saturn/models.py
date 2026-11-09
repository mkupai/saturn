"""Gradient-boosting classifiers with this project's default settings."""


def make_model(name, n_classes, parameters=None):
    """Create an untrained classifier for labels 0 .. n_classes - 1.

    The objective is binary for 2 classes and multiclass for more, so the
    same config works for binary and ternary targets. `parameters` from the
    config override the defaults below. Seeds are fixed so runs repeat.
    """
    multiclass = n_classes > 2
    parameters = parameters or {}

    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        defaults = {
            "objective": "multiclass" if multiclass else "binary",
            "metric": "multi_logloss" if multiclass else "auc",
            "lambda_l1": 0.8,
            "lambda_l2": 0.4,
            "max_depth": 10,
            "n_jobs": 4,
            "verbosity": -1,
            "random_state": 0,
        }
        return LGBMClassifier(**{**defaults, **parameters})

    if name == "xgboost":
        from xgboost import XGBClassifier

        defaults = {
            "objective": "multi:softprob" if multiclass else "binary:logistic",
            "eval_metric": "mlogloss" if multiclass else "auc",
            "lambda": 0.8,
            "alpha": 0.4,
            "max_depth": 10,
            "max_delta_step": 1,
            "n_jobs": 4,
            "random_state": 0,
        }
        return XGBClassifier(**{**defaults, **parameters})

    if name == "catboost":
        from catboost import CatBoostClassifier

        defaults = {
            "loss_function": "MultiClass" if multiclass else "Logloss",
            "eval_metric": "MultiClass" if multiclass else "AUC",
            "l2_leaf_reg": 3,
            "depth": 10,
            "boosting_type": "Plain",
            "leaf_estimation_iterations": 1,
            "thread_count": 4,
            "verbose": False,
            "allow_writing_files": False,
            "random_seed": 0,
        }
        return CatBoostClassifier(**{**defaults, **parameters})

    raise ValueError(f"Unknown model {name!r}; use lightgbm, xgboost or catboost.")
