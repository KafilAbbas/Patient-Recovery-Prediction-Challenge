"""
Meta-Learner: XGBoost
Trains on OOF predictions from base models to create a stacking ensemble
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import cross_val_score
import optuna
import json
import hashlib

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not installed. Install with: pip install xgboost")

# Paths
n_trials = 100  # Number of Optuna trials
SCRIPT_DIR = Path(__file__).resolve().parent
META_ROOT = SCRIPT_DIR.parent
OOF_DIR = META_ROOT / "OOF_Predictions"
OUTPUT_DIR = SCRIPT_DIR / "XGBoost_outputs"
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
        if 'oof_pred' in oof_df.columns:
            pred_values = oof_df['oof_pred'].values
        elif 'Recovery_Time_Predicted' in oof_df.columns:
            pred_values = oof_df['Recovery_Time_Predicted'].values
        elif 'prediction' in oof_df.columns:
            pred_values = oof_df['prediction'].values
        else:
            pred_values = oof_df.iloc[:, 0].values
        
        # Handle length mismatch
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
        
        for sub_path in possible_paths:
            if sub_path.exists():
                sub_df = pd.read_csv(sub_path)
                
                # Get prediction column
                if 'Recovery Index' in sub_df.columns:
                    pred_col = 'Recovery Index'
                elif 'Recovery_Time' in sub_df.columns:
                    pred_col = 'Recovery_Time'
                elif 'Recovery_Time_Predicted' in sub_df.columns:
                    pred_col = 'Recovery_Time_Predicted'
                else:
                    pred_col = sub_df.columns[1]
                
                pred_values = sub_df[pred_col].values
                
                # Handle length mismatch
                if len(pred_values) > len(test_meta):
                    print(f"  [WARNING] {model_name}: Trimming test predictions from {len(pred_values)} to {len(test_meta)} rows")
                    pred_values = pred_values[:len(test_meta)]
                elif len(pred_values) < len(test_meta):
                    raise ValueError(f"{model_name}: Test predictions ({len(pred_values)}) < test data ({len(test_meta)})")
                
                test_meta[model_name] = pred_values
                print(f"  [OK] Loaded {model_name}")
                found = True
                break
    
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
    """Optuna objective function"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 2, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0),
        'random_state': 42
    }
    
    model = XGBRegressor(**params)
    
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
    if not XGBOOST_AVAILABLE:
        print("Error: XGBoost is not installed. Install with: pip install xgboost")
        return
    
    print("="*60)
    print("Meta-Learner: XGBoost")
    print("="*60)
    
    features_changed, cached_report, status = check_feature_config_changed()
    
    if not features_changed:
        action = prompt_user_action(cached_report, status)
        
        if action == '2':
            print("\nUsing cached best parameters...")
            meta_features = load_oof_predictions()
            X = meta_features.drop(['Patient_ID', 'Recovery_Time'], axis=1)
            y = meta_features['Recovery_Time']
            
            model = XGBRegressor(**cached_report['best_params'])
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
            centralized_path = submission_files_dir / "Meta_XGBoost_submission.csv"
            submission.to_csv(centralized_path, index=False)
            print(f"Saved submission to {centralized_path}")
            
            return
        
        elif action == '3':
            print("\nStarting fresh...")
            import shutil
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
    
    study_path = OUTPUT_DIR / "optuna_study.db"
    study_name = "xgboost_meta_study"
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
    
    print("\nTraining final model...")
    final_model = XGBRegressor(**best_params)
    final_model.fit(X, y)
    

    # Display learned weights for each base model
    print("" + "="*60)
    print("Learned Weights for Each Base Model")
    print("="*60)
    feature_names = X.columns.tolist()
    
    # For tree models, use feature_importances_
    if hasattr(final_model, 'feature_importances_'):
        weights = final_model.feature_importances_
        weight_label = "Importance"
    else:
        weights = final_model.coef_
        weight_label = "Weight"
    
    # Create weight summary
    weight_info = []
    for name, weight in zip(feature_names, weights):
        weight_info.append({'model': name, weight_label.lower(): float(weight)})
    
    # Sort by absolute weight (importance)
    weight_info_sorted = sorted(weight_info, key=lambda x: abs(list(x.values())[1]), reverse=True)
    
    for info in weight_info_sorted:
        model_name = info['model']
        value = info.get('weight', info.get('importance', 0))
        print(f"  {model_name:20s}: {value:+.6f}")
    
    # XGBoost doesn't have a traditional intercept like linear models
    # It uses base_score as the initial prediction
    if hasattr(final_model, 'intercept_'):
        try:
            # Handle both scalar and array intercepts
            intercept_value = final_model.intercept_
            if hasattr(intercept_value, '__len__'):
                intercept_value = float(intercept_value[0])
            else:
                intercept_value = float(intercept_value)
            print(f"  {'Base Score':20s}: {intercept_value:+.6f}")
            report['base_score'] = intercept_value
        except (TypeError, IndexError):
            pass  # Skip if intercept format is unexpected
    
    # Save weights to report
    report['weights'] = weight_info_sorted
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Updated report with {weight_label.lower()}s: {report_path}")


    test_meta = load_test_predictions()
    X_test = test_meta.drop(['Patient_ID'], axis=1)
    test_pred = final_model.predict(X_test)
    
    submission = pd.DataFrame({
        'Id': test_meta['Patient_ID'],
        'Recovery Index': test_pred
    })
    
    submission_path = OUTPUT_DIR / "submission.csv"
    submission.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")
    
    submission_files_dir = META_ROOT.parent / "SubmissionFiles"
    submission_files_dir.mkdir(parents=True, exist_ok=True)
    centralized_path = submission_files_dir / "Meta_XGBoost_submission.csv"
    submission.to_csv(centralized_path, index=False)
    print(f"Saved submission to {centralized_path}")
    
    print("\n" + "="*60)
    print("[OK] Meta-learner training complete!")
    print("="*60)


if __name__ == "__main__":
    train_meta_learner()
