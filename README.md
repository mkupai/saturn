# saturn

This repository provides a framework to train machine learning classifiers (LightGBM, XGBoost, CatBoost) on spread data, generate classification reports, and evaluate trading performance using backtests. It is designed for time series classification problems where features include lagged values, rolling statistics, and calendar effects (holidays, time-of-day, etc.). 

## Features
- Flexible preprocessing pipeline: add time features (hour, day-of-week, etc.), periodic encodings (sine/cosine of seasonal cycles), lagged features, rolling-window features, holiday calendar integration.  
- Model support: LightGBM, XGBoost, CatBoost, and Custom. Every model works with binary and ternary targets: labels are encoded internally and the objective (binary or multiclass) is chosen from the classes in each training fold.
- Walk-forward validation over unique timestamps: rows are sorted by time, folds never share a timestamp between train and test (also with several groups), and an optional `embargo` leaves a gap before each test fold.  
- Reporting: classification metrics (accuracy, precision, recall, F1, AUC, confusion matrix), ROC curve plotting, and trading backtest reports (PnL, long/short performance).  

The preprocessing pipeline will create the classification target automatically.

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

Set `timezone` in the config to the zone your timestamps are recorded in (for example `Europe/Berlin`). Timestamps without an offset are read as local times in that zone, including the repeated hour when daylight saving ends, so calendar and holiday features follow the local clock. The default is `UTC`.

## Output
- Classification report: Accuracy, Precision, Recall, F1, AUC score, Confusion matrix, Log loss.
- ROC curve plotted with AUC annotation.
- Trading report: aggregated PnL by day/hour, long/short trade breakdown, Sharpe ratio computed on daily PnL (annualised with 365 days by default).

## Analysis 
Both XGBoost and a LightGBM models have been trained and evaluated. The results can be found [here](https://github.com/qmlai/saturn/blob/main/docs/analysis.md)


## Extending
- Compose preprocessing features in `PreprocessingPipeline`.
- Adjust model, target, feature, and training settings in the YAML config.
- Add new model wrappers in model.py.
- Extend reporting in `saturn/postprocessing/report.py` for custom trading KPIs.

## Roadmap / TODO

- Hyperparameter tuning with Optuna  
- Fetch market & system data directly from TSOs APIs  
- Add support for more models (RandomForest, Neural Nets)  
- Dockerize + model registry for reproducible training  
