# Pure Linear Regression Model

## Overview
This is a **pure, simple Linear Regression model** using Ordinary Least Squares (OLS) with **NO regularization** and **NO hyperparameters to tune**.

## Key Characteristics

### What It Is:
- ✅ Pure LinearRegression from scikit-learn
- ✅ Ordinary Least Squares (OLS) 
- ✅ `fit_intercept=True`
- ✅ Simple baseline model
- ✅ Fast training (no optimization needed)

### What It's NOT:
- ❌ NOT Ridge Regression (no L2 penalty)
- ❌ NOT Lasso Regression (no L1 penalty)
- ❌ NO regularization of any kind
- ❌ NO hyperparameters to optimize

## Difference from Other Models

| Model | Regularization | Hyperparameters | Use Case |
|-------|----------------|-----------------|----------|
| **PureLinearRegression** | None | None | Simple baseline |
| LinearRegression (folder) | L2 (Ridge) | alpha | Regularized version |
| RidgeRegression | L2 | alpha | Prevent overfitting |
| LassoRegression | L1 | alpha | Feature selection |

## Usage

```bash
cd Models/PureLinearRegression
python train.py
```

## Features

1. **Feature Engineering**: Uses same `feature_config.json` as other models
2. **10-Fold Cross-Validation**: Reliable performance estimation
3. **OOF Predictions**: For meta-learner stacking
4. **No Optimization**: Instant training (no trials needed)
5. **Automatic Caching**: Detects feature config changes

## Output Files

```
PureLinearRegression_outputs/
├── cv_report.json           # CV metrics (RMSE, R2)
├── submission.csv           # Test predictions
├── oof_predictions.csv      # Out-of-fold for stacking
├── test_predictions.csv     # Raw test predictions
├── correlations.csv         # Feature correlations
├── correlations.json        # JSON format
├── correlation_heatmap.png  # Visualization
└── .feature_hash            # Config tracking
```

## When to Use This Model

### Good For:
- ✅ Quick baseline to compare against
- ✅ Understanding feature importance (coefficients)
- ✅ High multicollinearity not present
- ✅ Simple, interpretable model needed

### Not Good For:
- ❌ High multicollinearity (use Ridge instead)
- ❌ Many irrelevant features (use Lasso instead)
- ❌ Overfitting problems (use regularized models)

## Mathematical Form

```
y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```

Where:
- No penalty term
- Coefficients estimated by minimizing sum of squared residuals
- Closed-form solution: β = (X'X)⁻¹X'y

## Advantages

1. **Fast**: No hyperparameter optimization
2. **Interpretable**: Direct coefficient interpretation
3. **Simple**: Easy to understand and explain
4. **Exact Solution**: No iterative optimization needed

## Disadvantages

1. **No Regularization**: Can overfit with many features
2. **Multicollinearity Issues**: Unstable with correlated features
3. **No Feature Selection**: Uses all features
4. **Outlier Sensitive**: No robustness mechanisms

## Expected Performance

Typically:
- Similar or slightly worse than Ridge
- Better than Lasso if all features are relevant
- Good baseline for comparison

## Integration with Meta-Learners

OOF predictions from this model can be used in meta-learner stacking alongside:
- Ridge (your LinearRegression folder)
- Lasso
- XGBoost
- RandomForest
- GradientBoosting
- KNN

## Notes

- This is what `sklearn.linear_model.LinearRegression` does by default
- No `alpha` parameter (that's for Ridge/Lasso)
- No optimization loops - trains instantly
- Perfect for quick experiments and baselines
