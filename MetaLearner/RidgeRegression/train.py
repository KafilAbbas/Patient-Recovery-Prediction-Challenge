"""
Meta-Learner: Ridge Regression
Trains on OOF predictions from base models to create a stacking ensemble
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
import optuna
import json
import hashlib
import shutil

# Paths
n_trials = 1000  # Number of Optuna trials
SCRIPT_DIR = Path(__file__).resolve().parent
META_ROOT = SCRIPT_DIR.parent
OOF_DIR = META_ROOT / "OOF_Predictions"
OUTPUT_DIR = SCRIPT_DIR / "RidgeRegression_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TRAIN_PATH = META_ROOT.parent / "Patient-Recovery-Prediction-Challenge" / "train.csv"
TEST_PATH = META_ROOT.parent / "Patient-Recovery-Prediction-Challenge" / "test.csv"


def load_oof_predictions():
    """Load and merge all OOF predictions from base models"""
    print("Loading OOF predictions...")
    
    oof_files = sorted(list(OOF_DIR.glob("*_oof.csv")))
    if not oof_files:
        raise FileNotFoundError(f"No OOF predictions found in {OOF_DIR}. Run collect_oof.py first!")
    
    train_df = pd.read_csv(TRAIN_PATH)
    # Use correct column names: 'Id' and 'Recovery Index'
    actual_df = train_df[['Id', 'Recovery Index']].copy()
    actual_df = actual_df.rename(columns={'Id': 'Patient_ID', 'Recovery Index': 'Recovery_Time'})
    
    meta_features = actual_df.copy()
    
    for oof_file in oof_files:
        model_name = oof_file.stem.replace('_oof', '')
        oof_df = pd.read_csv(oof_file)
        
        # OOF predictions don't have Patient_ID, just add them by index
        # They're in the same order as train.csv
        if 'oof_pred' in oof_df.columns:
            pred_values = oof_df['oof_pred'].values
        elif 'Recovery_Time_Predicted' in oof_df.columns:
            pred_values = oof_df['Recovery_Time_Predicted'].values
        elif 'prediction' in oof_df.columns:
            pred_values = oof_df['prediction'].values
        else:
            # Use first column if no standard name found
            pred_values = oof_df.iloc[:, 0].values
        
        # Handle length mismatch: OOF may be from old train.csv, take only needed rows
        if len(pred_values) > len(meta_features):
            print(f"  [WARNING] {model_name}: Trimming OOF predictions from {len(pred_values)} to {len(meta_features)} rows")
            pred_values = pred_values[:len(meta_features)]
        elif len(pred_values) < len(meta_features):
            raise ValueError(f"{model_name}: OOF predictions ({len(pred_values)}) < train data ({len(meta_features)})")
        
        meta_features[model_name] = pred_values
        print(f"  [OK] Loaded {model_name}")
    
    print(f"\nMeta-features shape: {meta_features.shape}")
    return meta_features


def load_test_predictions():
    """Load test predictions from all base models"""
    print("\nLoading test predictions...")
    
    test_df = pd.read_csv(TEST_PATH)
    # Use correct column name: 'Id'
    test_meta = test_df[['Id']].copy()
    test_meta = test_meta.rename(columns={'Id': 'Patient_ID'})
    
    oof_files = sorted(list(OOF_DIR.glob("*_oof.csv")))
    model_names = [f.stem.replace('_oof', '') for f in oof_files]
    models_root = META_ROOT.parent / "Models"
    
    for model_name in model_names:
        possible_paths = [
            models_root / model_name / f"{model_name}_outputs" / "submission.csv",
            META_ROOT.parent / "SubmissionFiles" / f"{model_name}_submission.csv",
        ]
        
        found = False
        for sub_path in possible_paths:
            if sub_path.exists():
                sub_df = pd.read_csv(sub_path)
                
                # Get prediction column (usually 'Recovery Index' in submissions)
                if 'Recovery Index' in sub_df.columns:
                    pred_col = 'Recovery Index'
                elif 'Recovery_Time' in sub_df.columns:
                    pred_col = 'Recovery_Time'
                elif 'Recovery_Time_Predicted' in sub_df.columns:
                    pred_col = 'Recovery_Time_Predicted'
                else:
                    # Use second column (first is usually ID)
                    pred_col = sub_df.columns[1]
                
                pred_values = sub_df[pred_col].values
                
                # Handle length mismatch: submissions may be from old test.csv
                if len(pred_values) > len(test_meta):
                    print(f"  [WARNING] {model_name}: Trimming test predictions from {len(pred_values)} to {len(test_meta)} rows")
                    pred_values = pred_values[:len(test_meta)]
                elif len(pred_values) < len(test_meta):
                    raise ValueError(f"{model_name}: Test predictions ({len(pred_values)}) < test data ({len(test_meta)})")
                
                test_meta[model_name] = pred_values
                print(f"  [OK] Loaded {model_name}")
                found = True
                break
        
        if not found:
            print(f"  [X] Warning: Test predictions not found for {model_name}")
    
    print(f"Test meta-features shape: {test_meta.shape}")
    return test_meta


def calculate_feature_hash(meta_features):
    """Calculate hash of meta-feature columns"""
    feature_cols = sorted([col for col in meta_features.columns if col not in ['Patient_ID', 'Recovery_Time']])
    feature_str = ','.join(feature_cols)
    return hashlib.md5(feature_str.encode()).hexdigest()


def check_feature_config_changed():
    """Check if meta-features have changed"""
    hash_file = OUTPUT_DIR / ".feature_hash"
    report_file = OUTPUT_DIR / "cv_report.json"
    
    meta_features = load_oof_predictions()
    current_hash = calculate_feature_hash(meta_features)
    
    if not hash_file.exists():
        return True, None, None
    
    with open(hash_file, 'r') as f:
        saved_hash = f.read().strip()
    
    if current_hash != saved_hash:
        return True, None, "changed"
    
    if report_file.exists():
        with open(report_file, 'r') as f:
            cached_report = json.load(f)
        return False, cached_report, "unchanged"
    
    return True, None, None


def save_feature_hash(meta_features):
    """Save hash of current meta-features"""
    hash_file = OUTPUT_DIR / ".feature_hash"
    current_hash = calculate_feature_hash(meta_features)
    with open(hash_file, 'w') as f:
        f.write(current_hash)


def prompt_user_action(cached_report=None, status="unchanged"):
    """Prompt user for action"""
    if status == "unchanged":
        print("\n" + "="*60)
        print("Meta-features UNCHANGED - Cached Parameters Available")
        print("="*60)
        print(f"Previous RMSE: {cached_report['rmse']:.6f}")
        print(f"Total trials completed: {cached_report.get('total_trials', 'Unknown')}")
        print(f"Best parameters: {json.dumps(cached_report['best_params'], indent=2)}")
        print("\nOptions:")
        print("  1. Continue optimization (add more trials)")
        print("  2. Use cached best parameters (fast validation)")
        print("  3. Start fresh (clear all previous trials)")
        
        while True:
            choice = input("\nEnter choice (1/2/3): ").strip()
            if choice in ['1', '2', '3']:
                return choice
            print("Invalid choice. Please enter 1, 2, or 3.")
    
    else:
        print("\n" + "="*60)
        print("Meta-features CHANGED - Previous Parameters Invalid")
        print("="*60)
        print("Options:")
        print("  1. Start optimization with new meta-features")
        print("  2. Cancel")
        
        while True:
            choice = input("\nEnter choice (1/2): ").strip()
            if choice in ['1', '2']:
                return choice
            print("Invalid choice. Please enter 1 or 2.")


def objective(trial, X, y):
    """Optuna objective function for Ridge Regression with fit_intercept"""
    alpha = trial.suggest_float('alpha', 0.001, 100.0, log=True)
    
    model = Ridge(alpha=alpha, random_state=42)
    
    cv_scores = cross_val_score(
        model, X, y, 
        cv=10, 
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )
    
    rmse = np.sqrt(-cv_scores.mean())
    return rmse


def train_meta_learner():
    """Main training function"""
    print("="*60)
    print("Meta-Learner: Ridge Regression")
    print("="*60)
    
    features_changed, cached_report, status = check_feature_config_changed()
    
    # Only prompt if there are cached parameters (not first run)
    if not features_changed and cached_report is not None:
        action = prompt_user_action(cached_report, status)
        
        if action == '2':
            print("\nUsing cached best parameters...")
            meta_features = load_oof_predictions()
            X = meta_features.drop(['Patient_ID', 'Recovery_Time'], axis=1)
            y = meta_features['Recovery_Time']
            
            model = Ridge(**cached_report['best_params'])
            cv_scores = cross_val_score(
                model, X, y, cv=10, 
                scoring='neg_mean_squared_error', n_jobs=-1
            )
            rmse = np.sqrt(-cv_scores.mean())
            
            print(f"\n[OK] Validation RMSE: {rmse:.6f}")
            
            model.fit(X, y)
            test_meta = load_test_predictions()
            X_test = test_meta.drop(['Patient_ID'], axis=1)
            test_pred = model.predict(X_test)
            
            submission = pd.DataFrame({
                'Id': test_meta['Patient_ID'],
                'Recovery Index': test_pred
            })
            
            submission_path = OUTPUT_DIR / "submission.csv"
            submission.to_csv(submission_path, index=False)
            print(f"Saved submission to {submission_path}")
            
            submission_files_dir = META_ROOT.parent / "SubmissionFiles"
            submission_files_dir.mkdir(parents=True, exist_ok=True)
            centralized_path = submission_files_dir / "Meta_RidgeRegression_submission.csv"
            submission.to_csv(centralized_path, index=False)
            print(f"Saved submission to {centralized_path}")
            
            return
        
        elif action == '3':
            print("\nStarting fresh...")
            if OUTPUT_DIR.exists():
                shutil.rmtree(OUTPUT_DIR)
            OUTPUT_DIR.mkdir(exist_ok=True)
    
    elif status == "changed":
        action = prompt_user_action(None, status)
        if action == '2':
            print("Cancelled.")
            return
    
    meta_features = load_oof_predictions()
    save_feature_hash(meta_features)
    
    X = meta_features.drop(['Patient_ID', 'Recovery_Time'], axis=1)
    y = meta_features['Recovery_Time']
    
    print(f"\nTraining meta-learner on {X.shape[1]} base model predictions...")
    print(f"Meta-features: {list(X.columns)}")
    
    # Create or load Optuna study
    study_path = OUTPUT_DIR / "optuna_study.db"
    study_name = "ridge_meta_study"
    storage = f"sqlite:///{study_path}"
    
    try:
        study = optuna.load_study(study_name=study_name, storage=storage)
        print(f"\nLoaded existing study with {len(study.trials)} trials")
    except KeyError:
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction='minimize',
            load_if_exists=True
        )
        print("\nCreated new optimization study")
    
    # Optimize with configurable trials
    print(f"\nRunning {n_trials} optimization trials...")
    study.optimize(
        lambda trial: objective(trial, X, y),
        n_trials=n_trials,
        show_progress_bar=True
    )
    
    best_params = study.best_params
    best_rmse = study.best_value
    total_trials = len(study.trials)
    
    print("\n" + "="*60)
    print("Optimization Complete")
    print("="*60)
    print(f"Total trials: {total_trials}")
    print(f"Best RMSE: {best_rmse:.6f}")
    print(f"Best parameters: {json.dumps(best_params, indent=2)}")
    
    # Save report
    report = {
        'rmse': best_rmse,
        'best_params': best_params,
        'total_trials': total_trials,
        'base_models_count': X.shape[1]
    }
    
    report_path = OUTPUT_DIR / "cv_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report to {report_path}")
    
    # Train final model
    print("\nTraining final model on all data...")
    final_model = Ridge(**best_params)
    final_model.fit(X, y)
    
    # Display learned weights for each base model
    print("\n" + "="*60)
    print("Learned Weights for Each Base Model")
    print("="*60)
    feature_names = X.columns.tolist()
    weights = final_model.coef_
    
    # Create weight summary
    weight_info = []
    for name, weight in zip(feature_names, weights):
        weight_info.append({'model': name, 'weight': float(weight)})
    
    # Sort by absolute weight (importance)
    weight_info_sorted = sorted(weight_info, key=lambda x: abs(x['weight']), reverse=True)
    
    for info in weight_info_sorted:
        print(f"  {info['model']:20s}: {info['weight']:+.6f}")
    
    print(f"  {'Intercept':20s}: {final_model.intercept_:+.6f}")
    
    # Save weights to report
    report['weights'] = weight_info_sorted
    report['intercept'] = float(final_model.intercept_)
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nUpdated report with weights: {report_path}")
    
    # Load test and predict
    test_meta = load_test_predictions()
    X_test = test_meta.drop(['Patient_ID'], axis=1)
    test_pred = final_model.predict(X_test)
    
    # Save submission
    submission = pd.DataFrame({
        'Id': test_meta['Patient_ID'],
        'Recovery Index': test_pred
    })
    
    submission_path = OUTPUT_DIR / "submission.csv"
    submission.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")
    
    submission_files_dir = META_ROOT.parent / "SubmissionFiles"
    submission_files_dir.mkdir(parents=True, exist_ok=True)
    centralized_path = submission_files_dir / "Meta_RidgeRegression_submission.csv"
    submission.to_csv(centralized_path, index=False)
    print(f"Saved submission to {centralized_path}")
    
    print("\n" + "="*60)
    print("[OK] Meta-learner training complete!")
    print("="*60)


if __name__ == "__main__":
    train_meta_learner()

