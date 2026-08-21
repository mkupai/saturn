import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import polars as pl
from sklearn.multioutput import ClassifierChain
from sklearn.tree import DecisionTreeClassifier

from saturn.data import DataPreprocessor
from saturn.preprocessing import (
    CalendarFeatures,
    ChainTarget,
    CyclicalTimeFeatures,
    DataSchema,
    LagFeatures,
    MeanThreshold,
    PreprocessingPipeline,
    RollingFeatures,
)
from saturn.report import make_trading_report, store_fold_data_chain


def test_chain_polars_migration_preserves_predictions_and_trading_report():
    row = np.arange(80)
    spread = np.tile([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0], 10)
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=80, freq="h", tz="UTC"),
            "wind": np.sin(row / 4) * 10,
            "solar": np.maximum(0, np.sin((row % 24) * np.pi / 24)) * 5,
            "load": 100 + row % 12,
            "spread": spread,
        }
    )
    holidays = [datetime.date(2024, 1, 1)]

    legacy_features, legacy_target, legacy_metadata = DataPreprocessor(
        raw,
        holidays=holidays,
        use_time_features=True,
        use_periodic_features=True,
        use_rolling_features=True,
        use_lag_features=True,
        rolling_columns=["wind"],
        lag_columns=["wind"],
        window_sizes=[3],
        lag_sizes=[1],
        target_type="chain",
    ).preprocess()

    polars_input = pl.DataFrame(
        {
            "date": raw["date"].tolist(),
            "wind": raw["wind"].to_numpy(),
            "solar": raw["solar"].to_numpy(),
            "load": raw["load"].to_numpy(),
            "spread": raw["spread"].to_numpy(),
        }
    )
    threshold = MeanThreshold().calculate(polars_input, "spread")
    dataset = PreprocessingPipeline(
        schema=DataSchema(base_features=("wind", "solar", "load")),
        feature_generators=(
            CalendarFeatures(tuple(holidays)),
            CyclicalTimeFeatures(),
            RollingFeatures(columns=("wind",), windows=(3,)),
            LagFeatures(columns=("wind",), lags=(1,)),
        ),
        target_generator=ChainTarget(threshold),
    ).prepare(polars_input)

    legacy_names = tuple(legacy_features.columns)
    legacy_matrix = legacy_features.to_numpy(dtype=float)
    assert threshold == raw["spread"].mean()
    assert set(dataset.feature_names) == set(legacy_names)
    new_order = [dataset.feature_names.index(name) for name in legacy_names]
    new_features = dataset.features[:, new_order]

    np.testing.assert_allclose(new_features, legacy_matrix, atol=1e-12)
    np.testing.assert_array_equal(dataset.target, legacy_target.to_numpy())
    assert dataset.metadata["date"].to_list() == legacy_metadata["date"].tolist()
    np.testing.assert_array_equal(
        dataset.metadata["spread"].to_numpy(),
        legacy_metadata["spread"].to_numpy(),
    )

    train_end = 50
    legacy_model = ClassifierChain(
        estimator=DecisionTreeClassifier(max_depth=4, random_state=0),
        order=[0, 1],
        random_state=0,
    )
    new_model = ClassifierChain(
        estimator=DecisionTreeClassifier(max_depth=4, random_state=0),
        order=[0, 1],
        random_state=0,
    )
    legacy_model.fit(
        legacy_matrix[:train_end],
        legacy_target.to_numpy()[:train_end],
    )
    new_model.fit(new_features[:train_end], dataset.target[:train_end])

    legacy_test_features = legacy_matrix[train_end:]
    new_test_features = new_features[train_end:]
    np.testing.assert_array_equal(
        new_model.predict(new_test_features),
        legacy_model.predict(legacy_test_features),
    )
    np.testing.assert_allclose(
        new_model.predict_proba(new_test_features),
        legacy_model.predict_proba(legacy_test_features),
    )

    legacy_results = defaultdict(list)
    new_results = defaultdict(list)
    legacy_test_metadata = pl.DataFrame(
        {
            "date": legacy_metadata["date"].tolist()[train_end:],
            "spread": legacy_metadata["spread"].to_numpy()[train_end:],
        }
    )
    store_fold_data_chain(
        legacy_results,
        legacy_model,
        legacy_test_features,
        legacy_target.to_numpy()[train_end:],
        legacy_test_metadata,
        legacy_names,
    )
    store_fold_data_chain(
        new_results,
        new_model,
        new_test_features,
        dataset.target[train_end:],
        dataset.metadata[train_end:],
        legacy_names,
    )

    assert legacy_results.keys() == new_results.keys()
    for name in legacy_results:
        np.testing.assert_array_equal(new_results[name], legacy_results[name])

    assert make_trading_report(pd.DataFrame(new_results)) == make_trading_report(
        pd.DataFrame(legacy_results)
    )
