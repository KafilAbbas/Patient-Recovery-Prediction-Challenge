# Lasso Regression Model

## Overview
Lasso Regression implementation for Patient Recovery Prediction with L1 regularization, 7-fold cross-validation, and Optuna hyperparameter tuning.

## Key Features
- **Model**: Lasso Regression (L1 regularization)
- **Cross-Validation**: 7-fold CV with shuffling
- **Hyperparameter Tuning**: Optuna with 100 trials for alpha optimization
- **Feature Engineering**: Uses modular feature engine from `Feature_Engine/`
- **Preprocessing**: StandardScaler + MinMaxScaler per feature config
- **Outputs**: OOF predictions, CV reports, correlations, test predictions

## Configuration
All settings in `train.py`:
- `N_SPLITS = 7`: Number of CV folds
- `OPTUNA_TRIALS = 100`: Hyperparameter optimization trials
- `DEFAULT_ALPHA = 0.1`: Default regularization strength
- `FEATURE_CONFIG`: Path to feature_config.json

## Features Used
Configured in `feature_config.json`:
1. Initial Health Score (MinMax scaled)
2. Therapy Hours (MinMax scaled)
3. Average Sleep Hours (MinMax scaled)
4. Follow-Up Sessions (MinMax scaled)
5. Lifestyle Activities (Binary: 0/1)
6. Initial Health Score ^ 2 (MinMax scaled)
7. safe_div(Initial Health Score, Therapy Hours) (MinMax scaled)
8. Therapy Hours * Lifestyle Activities (MinMax scaled)
9. log(Average Sleep Hours) (MinMax scaled)
10. sqrt(Initial Health Score) (MinMax scaled)
11. Average Sleep Hours / Therapy Hours (MinMax scaled)

## Usage
```bash
cd Models/LassoRegression
python train.py
```

## Outputs
All saved to `LassoRegression_outputs/`:
- `cv_report.json`: CV metrics and best hyperparameters
- `oof_predictions.csv`: Out-of-fold predictions
- `correlations.csv/json`: Feature correlation matrix
- `correlation_barplot.png`: Visualization of feature-target correlations
- `test_predictions.csv`: Predictions on test set
- `submission.csv`: Competition submission file

## Lasso Regression Details
- **Regularization**: L1 penalty (sum of absolute coefficients)
- **Effect**: Can shrink coefficients to exactly zero (feature selection)
- **Best for**: Sparse models with automatic feature selection
- **Alpha range**: 1e-6 to 10 (optimized by Optuna)
- **Max iterations**: 10000 (to ensure convergence)
