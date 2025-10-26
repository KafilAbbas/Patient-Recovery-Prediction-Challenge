# K-Nearest Neighbors (KNN) Regression Model

## Overview
This directory contains a K-Nearest Neighbors regression implementation for the Patient Recovery Prediction challenge. KNN is a non-parametric, instance-based learning algorithm that makes predictions based on the k most similar training examples.

## Algorithm Details

### What is KNN?
- **Instance-based learning**: Stores all training data and makes predictions by finding similar instances
- **Non-parametric**: Makes no assumptions about the underlying data distribution
- **Lazy learning**: No explicit training phase; all computation happens during prediction
- **Distance-based**: Uses distance metrics to find nearest neighbors

### Key Hyperparameters
1. **n_neighbors** (3-50): Number of neighbors to consider
   - Lower values: More sensitive to local patterns, risk of overfitting
   - Higher values: Smoother decision boundaries, risk of underfitting
   
2. **weights** (uniform/distance):
   - **uniform**: All neighbors have equal weight
   - **distance**: Closer neighbors have more influence (weighted by inverse distance)
   
3. **p** (1 or 2): Distance metric parameter
   - **p=1**: Manhattan distance (L1 norm) - sum of absolute differences
   - **p=2**: Euclidean distance (L2 norm) - straight-line distance
   
4. **leaf_size** (10-50): Affects speed of neighbor search
   - Larger values: Faster construction, slower queries
   - Smaller values: Slower construction, faster queries

## File Structure
```
KNN/
├── train.py                 # Main training script
├── README.md               # This file
└── KNN_outputs/           # Generated after training
    ├── cv_report.json          # Cross-validation results
    ├── oof_predictions.csv     # Out-of-fold predictions
    ├── test_predictions.csv    # Test set predictions
    ├── submission.csv          # Kaggle submission format
    ├── correlations.csv        # Feature correlations
    ├── correlations.json       # Feature correlations (JSON)
    ├── correlation_barplot.png # Visualization
    ├── optuna_study.db        # Persistent optimization history
    └── .feature_hash          # Feature config tracking
```

## Usage

### Basic Training
```bash
cd "Models/KNN"
python train.py
```

### Configuration
Edit `train.py` to modify:
- `OPTUNA_TRIALS = 100`: Number of hyperparameter optimization trials
- `N_SPLITS = 10`: Number of cross-validation folds
- Default hyperparameters if not using Optuna

### Persistent Optimization
The model supports accumulating trials across multiple runs:
1. **First run**: Runs 100 trials, saves to `optuna_study.db`
2. **Second run** (features unchanged):
   - Option [1]: Use cached parameters (fast validation)
   - Option [2]: Add 100 more trials (200 total)
   - Option [3]: Start fresh (delete old results)

## Model Characteristics

### Strengths
✅ **No assumptions** about data distribution  
✅ **Simple and intuitive** - easy to understand  
✅ **Works well** with small to medium datasets  
✅ **Captures non-linear** relationships naturally  
✅ **No training phase** required

### Weaknesses
⚠️ **Computationally expensive** predictions (especially with large datasets)  
⚠️ **Sensitive to feature scaling** (we use StandardScaler to address this)  
⚠️ **Curse of dimensionality** with many features  
⚠️ **Sensitive to noisy data** and irrelevant features  
⚠️ **Memory intensive** (stores all training data)

## Implementation Details

### Preprocessing Pipeline
1. **Numeric features**: Mean imputation → StandardScaler (critical for KNN!)
2. **Categorical features**: Mode imputation → OneHotEncoding
3. **Domain features**: Same feature engineering as other models

### Why Scaling is Critical for KNN
KNN uses distance metrics, so features with larger ranges dominate the distance calculation. For example:
- Feature A: range [0, 1]
- Feature B: range [0, 1000]

Without scaling, Feature B would completely dominate the distance calculation, making Feature A nearly irrelevant. StandardScaler ensures all features contribute equally.

### Optimization Strategy
- **Sampler**: TPE (Tree-structured Parzen Estimator)
- **Objective**: Minimize cross-validated RMSE
- **Search space**:
  - n_neighbors: 3-50
  - weights: [uniform, distance]
  - p: [1, 2]
  - leaf_size: 10-50

## Performance Expectations

### Typical Results
- **Cross-validation RMSE**: 2.1-2.5 (varies with hyperparameters)
- **Training time**: Minimal (lazy learning)
- **Prediction time**: Slower than tree-based models (distance computation)
- **Optimization time**: ~20-40 minutes for 100 trials

### When to Use KNN
- ✅ Small to medium datasets (< 10,000 samples)
- ✅ Low to medium feature dimensionality
- ✅ Non-linear relationships expected
- ✅ No need for real-time predictions
- ✅ Good feature engineering in place

### When NOT to Use KNN
- ❌ Large datasets (> 50,000 samples)
- ❌ High dimensionality (> 50 features)
- ❌ Real-time prediction requirements
- ❌ Memory constraints
- ❌ Noisy, unprocessed features

## Comparison with Other Models

| Aspect | KNN | RandomForest | XGBoost |
|--------|-----|--------------|---------|
| Training Speed | Instant | Medium | Slow |
| Prediction Speed | Slow | Fast | Fast |
| Interpretability | Moderate | Low | Low |
| Feature Importance | No | Yes | Yes |
| Handles Non-linearity | Yes | Yes | Yes |
| Memory Usage | High | Medium | Low |
| Hyperparameter Sensitivity | High | Medium | High |

## Tips for Better Performance

1. **Feature Engineering**: Good features are critical for KNN
2. **Feature Selection**: Remove irrelevant/noisy features
3. **Dimensionality Reduction**: Consider PCA if many features
4. **Distance Weighting**: Try `weights='distance'` for better local sensitivity
5. **Cross-validation**: Always use CV to avoid overfitting
6. **Scaling**: Ensure StandardScaler is applied (already implemented)

## Troubleshooting

### Slow Predictions
- **Reduce n_neighbors**: Fewer distance computations
- **Increase leaf_size**: Faster neighbor search
- **Feature selection**: Fewer features = faster distance computation

### Poor Performance
- **Check feature scaling**: Verify StandardScaler is applied
- **Try distance weighting**: `weights='distance'`
- **Reduce k**: Try smaller n_neighbors
- **Feature engineering**: Add more informative features

### Memory Issues
- **Reduce training set size**: Sample the data
- **Feature selection**: Remove unnecessary features
- **Use simpler model**: Consider linear models for large datasets

## Output Files

### cv_report.json
```json
{
  "cv_rmse_mean": 2.15,
  "cv_rmse_folds": [2.14, 2.16, ...],
  "best_params": {
    "n_neighbors": 15,
    "weights": "distance",
    "p": 2,
    "leaf_size": 30
  },
  "total_trials": 100,
  "numeric_columns": [...],
  "categorical_columns": [...]
}
```

## References
- Original paper: Fix, E., & Hodges, J. L. (1951). Discriminatory analysis. *USAF School of Aviation Medicine*
- scikit-learn documentation: https://scikit-learn.org/stable/modules/neighbors.html
- Curse of dimensionality: Bellman, R. (1961). *Adaptive Control Processes*

## Authors & Acknowledgments
Part of the Patient Recovery Prediction Challenge solution portfolio.
