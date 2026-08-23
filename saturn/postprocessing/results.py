from dataclasses import dataclass, field


@dataclass(slots=True)
class ResultsCollector:
    """Predictions and trading results accumulated across folds."""

    timestamp: list = field(default_factory=list)
    actuals: list = field(default_factory=list)
    predictions: list = field(default_factory=list)
    probabilities: list = field(default_factory=list)
    long_signal: list = field(default_factory=list)
    short_signal: list = field(default_factory=list)
    long_pnl: list = field(default_factory=list)
    short_pnl: list = field(default_factory=list)
    pnl: list = field(default_factory=list)
