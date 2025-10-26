# RandomForest Regression Model

This folder contains a **RandomForest Regression** model for the Patient Recovery Prediction Challenge.

## Features

- **10-fold cross-validation** with shuffle
- **Optuna hyperparameter tuning** (5 trials for smoke testing)
- **Automatic correlation-based feature sorting** - features are ranked by importance
- **Shared feature engineering** using modular Feature_Engine
- **StandardScaler preprocessing** for numeric features
- **Out-of-fold (OOF) predictions** for model validation
- **Test set predictions** and submission file generation

## Hyperparameters Tuned

- `n_estimators`: Number of trees (50-200)
- `max_depth`: Maximum tree depth (3-15)
- `min_samples_split`: Minimum samples to split node (2-10)
- `min_samples_leaf`: Minimum samples in leaf (1-5)

## Configuration

Edit these settings in `train.py`:

```python
N_SPLITS = 10              # Number of CV folds
OPTUNA_TRIALS = 5          # Number of Optuna trials (reduced for smoke testing)
USE_OPTUNA = True          # Enable/disable optimization
TARGET_COLUMN = "Recovery Index"
```

## Usage

1. Ensure feature_config.json is configured with desired features
2. Run training:
   ```bash
   python train.py
   ```

## Output Files

All outputs are saved to `RandomForest_outputs/`:

- `cv_report.json` - Cross-validation results and best parameters
- `oof_predictions.csv` - Out-of-fold predictions
- `test_predictions.csv` - Test set predictions
- `submission.csv` - Kaggle submission format
- `correlations.csv` - Feature correlation matrix
- `correlation_barplot.png` - Visualization of feature importance

## Notes

- **5 trials only** - RandomForest can be slow, so trials are limited for smoke testing
- For production use, increase `OPTUNA_TRIALS` to 50-100
- Uses `n_jobs=-1` for parallel processing
- Features are automatically sorted by correlation with target on first run
