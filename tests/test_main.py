import numpy as np
import plotly.graph_objects as go

from saturn.config import Config, Features, Model, Schema, Training
from saturn.main import run


def test_run_end_to_end_on_a_small_csv(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    rows = [
        f"2024-01-01 {hour:02d}:{minute:02d}:00,{rng.normal():.3f},{rng.normal():.3f}"
        for hour in range(24)
        for minute in (0, 15, 30, 45)
    ]
    data_path = tmp_path / "data.csv"
    data_path.write_text("date,wind,spread\n" + "\n".join(rows) + "\n")
    config = Config(
        data_path=data_path,
        timezone="Europe/Berlin",
        schema=Schema(base_features=["wind"], lag_columns=["spread"]),
        features=Features(lags=[1, 4]),
        model=Model(parameters={"n_estimators": 5, "min_child_samples": 1}),
        training=Training(n_splits=2, test_size=8),
    )
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda figure: shown.append(figure))

    predictions = run(config, report_path=tmp_path / "report.txt")

    assert predictions.height == 16
    assert {"pnl", "prob_0", "prob_1"} <= set(predictions.columns)
    assert "Accuracy" in (tmp_path / "report.txt").read_text()
    assert "Trading performance" in capsys.readouterr().out
    assert len(shown) == 3
