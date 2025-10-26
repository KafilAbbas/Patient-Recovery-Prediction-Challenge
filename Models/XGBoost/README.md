# XGBoost Regression Model

This folder contains an **XGBoost Regression** model for the Patient Recovery Prediction Challenge.

## Features

- **10-fold cross-validation** with shuffle
- **Optuna hyperparameter tuning** (5 trials for smoke testing)
- **Automatic correlation-based feature sorting** - features are ranked by importance
- **Shared feature engineering** using modular Feature_Engine
- **StandardScaler preprocessing** for numeric features
- **Out-of-fold (OOF) predictions** for model validation
- **Test set predictions** and submission file generation

## Hyperparameters Tuned

- `n_estimators`: Number of boosting rounds (50-200)
- `max_depth`: Maximum tree depth (3-10)
- `learning_rate`: Step size shrinkage (0.01-0.3)
- `subsample`: Subsample ratio of training instances (0.6-1.0)
- `colsample_bytree`: Subsample ratio of features (0.6-1.0)

## Configuration

Edit these settings in `train.py`:

```python
N_SPLITS = 10              # Number of CV folds
OPTUNA_TRIALS = 5          # Number of Optuna trials (reduced for smoke testing)
USE_OPTUNA = True          # Enable/disable optimization
TARGET_COLUMN = "Recovery Index"
```

## Prerequisites

Install XGBoost before running:

```bash
pip install xgboost
```

Or install all requirements:

```bash
pip install -r requirements.txt
```

## Usage

1. Ensure feature_config.json is configured with desired features
2. Run training:
   ```bash
   python train.py
   ```

## Output Files

All outputs are saved to `XGBoost_outputs/`:

- `cv_report.json` - Cross-validation results and best parameters
- `oof_predictions.csv` - Out-of-fold predictions
- `test_predictions.csv` - Test set predictions
- `submission.csv` - Kaggle submission format
- `correlations.csv` - Feature correlation matrix
- `correlation_barplot.png` - Visualization of feature importance

## Notes

- **5 trials only** - XGBoost can be slow, so trials are limited for smoke testing
- For production use, increase `OPTUNA_TRIALS` to 50-100
- Uses `n_jobs=-1` for parallel processing
- Features are automatically sorted by correlation with target on first run
- Script will exit with error if XGBoost is not installed
