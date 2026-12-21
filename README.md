# saturn

This repository provides a framework to train machine learning classifiers (LightGBM, XGBoost, CatBoost) on time-series data, generate classification reports. It is designed for time series classification problems where features include l  agged values, rolling statistics, and calendar effects (holidays, time-of-day, etc.). 

## Features
- Features: calendar values and public holidays, sine/cosine encodings, lags and rolling statistics. Rolling windows use past rows only, so the current value never leaks into its own feature.
- Targets: binary (up/down) or ternary (down/flat/up), made from one source column. With `horizon: 0` the label is about the value itself (for series that already are a change, like a spread). With `horizon: 24` it is about the change over the next 24 rows, so any series can be used; rows must be evenly spaced in time.
- Models: LightGBM, XGBoost and CatBoost. The objective (binary or multiclass) follows the number of labels.
- Walk-forward validation over unique timestamps: rows are sorted by time, folds never share a timestamp between train and test (also with several groups), and an optional `embargo` leaves a gap before each test fold. `refit_every` retrains only every n folds (for example weekly) to save time.
- Reporting: classification metrics, ROC curves, feature importances,

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/qmlai/saturn.git
cd saturn
```

### 2. Install uv

On macOS and Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

See the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/) for Homebrew, WinGet, and other installation methods.

### 3. Install the project

From the repository directory, synchronize the environment:

```bash
uv sync
```

This installs a compatible Python version when needed, creates a virtual environment at `.venv`, and installs the project with its development dependencies.

### 4. Activate the environment (optional)

You can run project commands with `uv run` without activating the environment. To activate it manually, use:

On macOS and Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Run `deactivate` when you want to leave the environment.

## Usage

Run the application without activating the environment:

```bash
uv run python -m saturn.main --config config.yaml
```

If the environment is already active, run:

```bash
python -m saturn.main --config config.yaml
```

Relative data paths are resolved from the directory containing the config file.

To predict the newest timestamp of each series with a finished run, add the latest rows to the data file and run:

```bash
uv run python -m saturn.predict --run runs/<date_time>
```

Training tests the method on the past and saves the model; predicting uses that model on rows whose outcome is not known yet.

Set `timezone` in the config to the zone your timestamps are recorded in (for example `Europe/Berlin`). Timestamps without an offset are read as local times in that zone, including the repeated hour when daylight saving ends, so calendar and holiday features follow the local clock. The default is `UTC`.

## Output
Each run is saved to a new folder `runs/<date_time>/`:
- `report.txt`: classification metrics (accuracy, precision, recall, F1, log loss, AUC, confusion matrix) next to two baselines (always the most common label, same label as the previous step).
- `predictions.parquet`: one row per tested timestamp with the label, prediction, probabilities.
- `roc.html`, `feature_importances.html`: interactive plots.
- `config.yaml`: the exact settings used. Model seeds are fixed, so the same config gives the same results.
- `model.joblib`: the model trained on every labelled row, used by `saturn.predict`.

Each `saturn.predict` call adds `predictions/<date_time>/predictions.parquet` to the run folder: one row per series at the newest timestamp, with the predicted label and its probabilities.

## How the code is organised

Each file does one step, and `main.py` runs them in order:

| File | What it does |
| --- | --- |
| `saturn/config.py` | Settings, one dataclass per section of `config.yaml` |
| `saturn/data.py` | `load_data`: read the CSV and set the timezone |
| `saturn/features.py` | `add_calendar`, `add_lags`, `add_rolling`, `add_target`, and `build_dataset` to apply them |
| `saturn/models.py` | `make_model`: a classifier with the project defaults |
| `saturn/train.py` | `fit` one model, `time_splits` and `walk_forward`: train per fold, return a table of predictions |
| `saturn/evaluate.py` | Reports and plots computed from that predictions table |
| `saturn/main.py` | `run`: load, build, train, report, save the model |
| `saturn/predict.py` | `predict`: load a run's model and predict the newest rows |

To add a feature, write an `add_*` function in `features.py` and call it from `build_dataset`. To add a model, add a branch to `make_model`. To add a metric, read the predictions table in `evaluate.py`.

## Roadmap / TODO

- Hyperparameter tuning with Optuna  
- Model registry for reproducible training  
