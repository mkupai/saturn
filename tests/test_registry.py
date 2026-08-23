import polars as pl
import pytest

import saturn.registry as registry
from saturn.postprocessing import (
    store_fold_data,
    store_fold_data_chain,
    store_fold_data_ternary,
)
from saturn.preprocessing import BinaryTarget, ChainTarget, DataSchema, TernaryTarget


def test_model_registry_passes_parameters_to_the_selected_builder(monkeypatch):
    monkeypatch.setitem(
        registry.MODEL_REGISTRY,
        "test_model",
        (lambda parameters: parameters, "ternary"),
    )

    model, target_type = registry.create_model("test_model", {"depth": 4})

    assert model == {"depth": 4}
    assert target_type == "ternary"


@pytest.mark.parametrize(
    ("target_type", "target_class", "callback"),
    [
        ("binary", BinaryTarget, store_fold_data),
        ("ternary", TernaryTarget, store_fold_data_ternary),
        ("chain", ChainTarget, store_fold_data_chain),
    ],
)
def test_target_type_selects_the_target_and_callback(
    target_type,
    target_class,
    callback,
):
    data = pl.DataFrame({"spread": [-3.0, -1.0, 1.0, 7.0]})

    target = registry.create_target(target_type, data, DataSchema())

    assert isinstance(target, target_class)
    assert registry.get_callback(target_type) is callback
    if target_type == "chain":
        assert target.activation_threshold == 1.0


def test_target_registry_accepts_configurable_parameters():
    target = registry.create_target(
        "ternary",
        pl.DataFrame(),
        DataSchema(target_source="price_delta"),
        {"lower_threshold": -0.5, "upper_threshold": 0.5},
    )

    assert target.lower_threshold == -0.5
    assert target.upper_threshold == 0.5


def test_registry_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unsupported model type"):
        registry.create_model("unknown")
    with pytest.raises(ValueError, match="Unsupported target type"):
        registry.create_target("unknown", pl.DataFrame(), DataSchema())
    with pytest.raises(ValueError, match="Unsupported target type"):
        registry.get_callback("unknown")
