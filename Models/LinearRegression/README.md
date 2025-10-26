# LinearRegression (Ridge) training

This folder contains a small training script that performs preprocessing, 7-fold cross validation, optional Optuna tuning (for Ridge alpha), and writes out OOF predictions and a CV report.

Files:
- `train.py`: main script. Usage described below.
- `requirements.txt`: minimal dependencies.

Assumptions:
- If there is a column named `target`, `Target`, `Outcome`, `outcome`, `label`, or `y`, it will be used as the target. Otherwise the last column in `train.csv` is used as the target.
- The script expects a numeric target. If conversion fails, change/clean the CSV or specify the target manually in code.

How to run (PowerShell):

1. Install dependencies (in a venv):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r LinearRegression\requirements.txt
```

2. Run training with Optuna (50 trials by default):

```powershell
python LinearRegression\train.py --data train.csv --trials 50 --out LinearRegression\outputs
```

3. Run training without Optuna (use default alpha=1.0):

```powershell
python LinearRegression\train.py --data train.csv --no-opt --out LinearRegression\outputs
```

Outputs (in the `--out` folder):
- `oof_predictions.csv` — out-of-fold predictions for each training row.
- `cv_report.json` — JSON with per-fold RMSE, mean RMSE, best params, and detected columns.

Next steps / improvements:
- Add explicit target-column CLI flag if you prefer to control the target name.
- Add more feature engineering (interactions, date parsing, group statistics) after inspecting `train.csv`'s columns.
- Add unit tests and a small runner to validate reproducibility.
