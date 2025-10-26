"""
Pure Linear Regression Model (OLS - Ordinary Least Squares)
No regularization, no hyperparameters to tune
Simple baseline model for comparison
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import shutil

# Import the modular feature engineering engine
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Feature_Engine"))
from feature_engine import apply_feature_config

# ---------------------------
# Paths
# ---------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "PureLinearRegression_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

FEATURE_CONFIG_PATH = SCRIPT_DIR / "feature_config.json"
DATA_DIR = SCRIPT_DIR.parent.parent / "Patient-Recovery-Prediction-Challenge"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"


# ---------------------------
# Helper Functions
# ---------------------------
def check_feature_config_changed(feature_config_path: Path, output_dir: Path) -> tuple:
    """Check if feature configuration has changed since last run."""
    report_path = output_dir / "cv_report.json"
    feature_hash_path = output_dir / ".feature_hash"
    
    # Compute current feature config hash
    if feature_config_path.exists():
        with open(feature_config_path, 'r', encoding='utf-8') as f:
            current_config = f.read()
        import hashlib
        current_hash = hashlib.md5(current_config.encode()).hexdigest()
    else:
        current_hash = None
    
    # Check if previous results exist
    if not report_path.exists() or not feature_hash_path.exists():
        return False, None, "fresh"
    
    # Read previous hash
    with open(feature_hash_path, 'r') as f:
        previous_hash = f.read().strip()
    
    # Load previous report
    with open(report_path, 'r') as f:
        cached_report = json.load(f)
    
    # Compare hashes
    if current_hash != previous_hash:
        return True, cached_report, "changed"
    else:
        return False, cached_report, "unchanged"


def save_feature_hash(feature_config_path: Path, output_dir: Path):
    """Save hash of current feature configuration."""
    feature_hash_path = output_dir / ".feature_hash"
    
    with open(feature_config_path, 'r', encoding='utf-8') as f:
        current_config = f.read()
    import hashlib
    current_hash = hashlib.md5(current_config.encode()).hexdigest()
    
    with open(feature_hash_path, 'w') as f:
        f.write(current_hash)


def prompt_user_action(cached_report: dict = None, action: str = "unchanged") -> str:
    """Prompt user for action based on feature config status."""
    if action == "unchanged":
        print("\n" + "="*60)
        print("Feature Configuration UNCHANGED - Cached Results Available")
        print("="*60)
        print(f"Previous RMSE: {cached_report['rmse']:.6f}")
        print(f"Previous R2: {cached_report['r2']:.6f}")
        print("\nOptions:")
        print("  1. Use cached results (instant)")
        print("  2. Re-run training anyway")
        print("  3. Start fresh (clear all previous results)")
        
        while True:
            choice = input("\nEnter choice (1/2/3): ").strip()
            if choice in ['1', '2', '3']:
                return choice
            print("Invalid choice. Please enter 1, 2, or 3.")
    
    elif action == "changed":
        print("\n" + "="*60)
        print("Feature Configuration CHANGED - Previous Results Invalid")
        print("="*60)
        print("Previous features are no longer valid.")
        print("\nOptions:")
        print("  1. Train with new features")
        print("  2. Cancel")
        
        while True:
            choice = input("\nEnter choice (1/2): ").strip()
            if choice in ['1', '2']:
                return choice
            print("Invalid choice. Please enter 1 or 2.")
    
    else:  # fresh
        print("\n" + "="*60)
        print("No Previous Results - Starting Fresh Training")
        print("="*60)
        return "1"


def build_pipeline(numeric_features, categorical_features):
    """Build preprocessing pipeline."""
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'
    )
    
    # Pure Linear Regression - NO hyperparameters to tune
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression(fit_intercept=True, n_jobs=-1))
    ])
    
    return pipeline


def save_correlation_analysis(train_df, output_dir):
    """Save correlation analysis."""
    # Select numeric columns
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) < 2:
        print("Not enough numeric columns for correlation analysis")
        return
    
    # Calculate correlations
    corr_matrix = train_df[numeric_cols].corr()
    
    # Save as CSV
    corr_matrix.to_csv(output_dir / "correlations.csv")
    
    # Save as JSON
    corr_dict = corr_matrix.to_dict()
    with open(output_dir / "correlations.json", 'w') as f:
        json.dump(corr_dict, f, indent=2)
    
    # Create heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Correlation analysis saved to {output_dir}")


def train_model():
    """Main training function."""
    print("="*60)
    print("Pure Linear Regression Model (OLS)")
    print("No regularization, no hyperparameters")
    print("="*60)
    
    # Check feature configuration
    features_changed, cached_report, status = check_feature_config_changed(
        FEATURE_CONFIG_PATH, OUTPUT_DIR
    )
    
    # Only prompt if there are cached results
    if cached_report is not None:
        action = prompt_user_action(cached_report, status)
        
        if action == '1' and status == "unchanged":
            print("\nUsing cached results - no training needed!")
            print(f"RMSE: {cached_report['rmse']:.6f}")
            print(f"R2: {cached_report['r2']:.6f}")
            return
        
        elif action == '2' and status == "changed":
            print("Cancelled.")
            return
        
        elif action == '3':
            print("\nStarting fresh - clearing all previous results...")
            if OUTPUT_DIR.exists():
                shutil.rmtree(OUTPUT_DIR)
            OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Load and process data
    print("\nLoading data...")
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    
    # Apply feature engineering
    print("\nApplying feature engineering...")
    train_df, train_feature_names, _ = apply_feature_config(train_df, FEATURE_CONFIG_PATH, target_column='Recovery Index')
    test_df, test_feature_names, _ = apply_feature_config(test_df, FEATURE_CONFIG_PATH, target_column=None)
    
    # Save correlation analysis
    save_correlation_analysis(train_df, OUTPUT_DIR)
    
    # Separate features and target
    X = train_df.drop(['Recovery Index'], axis=1, errors='ignore')
    y = train_df['Recovery Index']
    X_test = test_df.copy()
    
    # Identify feature types
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    print(f"\nNumeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")
    
    # Build pipeline
    pipeline = build_pipeline(numeric_features, categorical_features)
    
    # Cross-validation
    print("\nPerforming 10-fold cross-validation...")
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    
    cv_rmse_scores = []
    cv_r2_scores = []
    oof_predictions = np.zeros(len(X))
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X), 1):
        X_train_fold = X.iloc[train_idx]
        y_train_fold = y.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y.iloc[val_idx]
        
        # Train
        pipeline.fit(X_train_fold, y_train_fold)
        
        # Predict
        y_pred = pipeline.predict(X_val_fold)
        oof_predictions[val_idx] = y_pred
        
        # Metrics
        rmse = np.sqrt(mean_squared_error(y_val_fold, y_pred))
        r2 = 1 - (np.sum((y_val_fold - y_pred)**2) / np.sum((y_val_fold - y_val_fold.mean())**2))
        
        cv_rmse_scores.append(rmse)
        cv_r2_scores.append(r2)
        
        print(f"Fold {fold:2d} - RMSE: {rmse:.6f}, R2: {r2:.6f}")
    
    # Overall CV metrics
    mean_rmse = np.mean(cv_rmse_scores)
    std_rmse = np.std(cv_rmse_scores)
    mean_r2 = np.mean(cv_r2_scores)
    std_r2 = np.std(cv_r2_scores)
    
    print("\n" + "="*60)
    print("Cross-Validation Results")
    print("="*60)
    print(f"RMSE: {mean_rmse:.6f} (+/- {std_rmse:.6f})")
    print(f"R2:   {mean_r2:.6f} (+/- {std_r2:.6f})")
    
    # Save OOF predictions
    oof_df = pd.DataFrame({'oof_pred': oof_predictions})
    oof_df.to_csv(OUTPUT_DIR / "oof_predictions.csv", index=False)
    print(f"\nSaved OOF predictions to {OUTPUT_DIR / 'oof_predictions.csv'}")
    
    # Train final model on all data
    print("\nTraining final model on all data...")
    pipeline.fit(X, y)
    
    # Get model coefficients (simplified - just show top features)
    model = pipeline.named_steps['regressor']
    
    print("\n" + "="*60)
    print("Model Information")
    print("="*60)
    print(f"Number of coefficients: {len(model.coef_)}")
    print(f"Intercept: {model.intercept_:+.6f}")
    print(f"\nTop 10 coefficients by absolute value:")
    
    # Create simple coefficient display
    for i, coef in enumerate(sorted(enumerate(model.coef_), key=lambda x: abs(x[1]), reverse=True)[:10]):
        idx, value = coef
        print(f"  Feature {idx:3d}: {value:+.6f}")
    
    # Make test predictions
    print("\nMaking test predictions...")
    test_predictions = pipeline.predict(X_test)
    
    # Save test predictions
    test_pred_df = pd.DataFrame({'prediction': test_predictions})
    test_pred_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    
    # Create submission
    submission = pd.DataFrame({
        'Id': test_df['Id'],
        'Recovery Index': test_predictions
    })
    submission.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print(f"Saved submission to {OUTPUT_DIR / 'submission.csv'}")
    
    # Save to centralized location
    submission_files_dir = SCRIPT_DIR.parent.parent / "SubmissionFiles"
    submission_files_dir.mkdir(parents=True, exist_ok=True)
    centralized_path = submission_files_dir / "PureLinearRegression_submission.csv"
    submission.to_csv(centralized_path, index=False)
    print(f"Saved submission to {centralized_path}")
    
    # Save report
    report = {
        'model': 'Pure Linear Regression (OLS)',
        'rmse': float(mean_rmse),
        'rmse_std': float(std_rmse),
        'r2': float(mean_r2),
        'r2_std': float(std_r2),
        'cv_folds': 10,
        'n_features': len(numeric_features) + len(categorical_features),
        'numeric_features': numeric_features,
        'categorical_features': categorical_features,
        'intercept': float(model.intercept_),
        'note': 'No hyperparameters - pure OLS (Ordinary Least Squares)'
    }
    
    with open(OUTPUT_DIR / "cv_report.json", 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report to {OUTPUT_DIR / 'cv_report.json'}")
    
    # Save feature hash
    save_feature_hash(FEATURE_CONFIG_PATH, OUTPUT_DIR)
    
    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)


if __name__ == "__main__":
    train_model()
