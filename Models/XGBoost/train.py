import json
import os
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("WARNING: XGBoost not installed. Please install it with: pip install xgboost")

# Add Feature_Engine to path for importing
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Feature_Engine"))
from feature_engine import apply_feature_config

# Add matplotlib for correlation visualization
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter issues
import matplotlib.pyplot as plt
import seaborn as sns



DATA_PATH = Path(__file__).resolve().parents[2] / "Patient-Recovery-Prediction-Challenge" / "train.csv"
TARGET_COLUMN = "Recovery Index"

# Optimization and training settings
N_SPLITS = 10
OPTUNA_TRIALS = 100  # Reduced for faster smoke testing
USE_OPTUNA = True
DEFAULT_N_ESTIMATORS = 100
DEFAULT_MAX_DEPTH = 6
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_SUBSAMPLE = 0.8
DEFAULT_COLSAMPLE_BYTREE = 0.8

# Output directory (relative to the XGBoost folder)
OUT_DIR = Path(__file__).resolve().parent / "XGBoost_outputs"
FEATURE_CONFIG = Path(__file__).resolve().parent / "feature_config.json"











# ---------------------------
# Helper Functions
# ---------------------------
def check_feature_config_changed(feature_config_path: Path, output_dir: Path) -> tuple:
    """
    Check if feature configuration has changed since last run.
    Returns: (features_changed: bool, cached_report: dict or None, action: str)
    """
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
        return False, None, "fresh"  # No previous results
    
    # Read previous hash
    with open(feature_hash_path, 'r') as f:
        previous_hash = f.read().strip()
    
    # Read previous report
    with open(report_path, 'r') as f:
        cached_report = json.load(f)
    
    features_changed = (current_hash != previous_hash)
    
    if not features_changed:
        # Features unchanged - offer to use cached params
        return False, cached_report, "unchanged"
    else:
        # Features changed - need to re-optimize or start fresh
        return True, cached_report, "changed"


def save_feature_hash(feature_config_path: Path, output_dir: Path):
    """Save hash of current feature configuration."""
    if feature_config_path.exists():
        with open(feature_config_path, 'r', encoding='utf-8') as f:
            current_config = f.read()
        import hashlib
        current_hash = hashlib.md5(current_config.encode()).hexdigest()
        
        output_dir.mkdir(parents=True, exist_ok=True)
        feature_hash_path = output_dir / ".feature_hash"
        with open(feature_hash_path, 'w') as f:
            f.write(current_hash)


def prompt_user_action(features_changed: bool, cached_report: dict, action: str) -> str:
    """
    Prompt user for action based on feature configuration status.
    Returns: 'optimize', 'cached', or 'fresh'
    """
    if action == "fresh":
        print("\n" + "="*70)
        print("No previous results found. Starting fresh optimization.")
        print("="*70 + "\n")
        return "optimize"
    
    if action == "unchanged":
        print("\n" + "="*70)
        print("✅ Feature configuration UNCHANGED from last run")
        print(f"   Previous CV RMSE: {cached_report.get('cv_rmse_mean', 'N/A'):.6f}")
        print(f"   Previous best params: {cached_report.get('best_params', {})}")
        print(f"   Total trials completed: {cached_report.get('total_trials', 'N/A')}")
        print("="*70)
        print("\nOptions:")
        print("  [1] Use cached parameters (skip optimization, fast)")
        print("  [2] Continue optimization (add more trials)")
        print("  [3] Start fresh (delete old results, re-optimize)")
        print("="*70)
        
        while True:
            choice = input("\nYour choice [1/2/3]: ").strip()
            if choice == "1":
                print("\n✅ Using cached parameters from previous run.\n")
                return "cached"
            elif choice == "2":
                print("\n🔄 Continuing optimization with additional trials.\n")
                return "optimize"
            elif choice == "3":
                print("\n🔄 Starting fresh optimization.\n")
                return "fresh"
            else:
                print("❌ Invalid choice. Please enter 1, 2, or 3.")
    
    if action == "changed":
        print("\n" + "="*70)
        print("⚠️  Feature configuration HAS CHANGED from last run")
        print(f"   Previous CV RMSE: {cached_report.get('cv_rmse_mean', 'N/A'):.6f}")
        print(f"   Previous best params: {cached_report.get('best_params', {})}")
        print("="*70)
        print("\n⚠️  WARNING: Using cached parameters with different features may not be optimal!")
        print("\nOptions:")
        print("  [1] Start fresh (recommended - delete old results, re-optimize)")
        print("  [2] Use cached parameters anyway (not recommended)")
        print("="*70)
        
        while True:
            choice = input("\nYour choice [1/2]: ").strip()
            if choice == "1":
                print("\n🔄 Starting fresh optimization with new features.\n")
                return "fresh"
            elif choice == "2":
                print("\n⚠️  Using cached parameters (may not be optimal with new features).\n")
                return "cached"
            else:
                print("❌ Invalid choice. Please enter 1 or 2.")


# ---------------------------
# Hard-coded configuration
# Edit these values directly in the file as needed.
# ---------------------------



def infer_target_column(df: pd.DataFrame):
    # Common target names
    for name in ("target", "Target", "TARGET", "outcome", "Outcome", "label", "Label", "y", "Y"):
        if name in df.columns:
            return name
    # fallback: assume last column is target
    return df.columns[-1]


def build_preprocessor(df: pd.DataFrame):
    # detect numeric and categorical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # Create OneHotEncoder with compatibility for scikit-learn versions
    try:
        # sklearn >=1.2 uses sparse_output
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # older sklearn versions use sparse
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", ohe),
                ]),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_cols, categorical_cols


def domain_preprocessing(df: pd.DataFrame):
    """Apply small, safe domain-specific transformations for the Patient Recovery dataset.

    - Drop `Id` if present.
    - Rename columns to snake_case for convenience.
    - Map `Lifestyle Activities` Yes/No to 1/0.
    - Create a couple of simple features: therapy_per_followup and initial_health_sq.
    """
    df = df.copy()
    id_series = None
    # Extract Id column if present (keep it for submission) and drop from features
    if "Id" in df.columns:
        id_series = df["Id"].copy()
        df = df.drop(columns=["Id"])

    # Standardize column names: replace spaces with underscores
    rename_map = {c: c.strip().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=rename_map)

    # Map Lifestyle_Activities Yes/No to 1/0
    la_col = None
    for cand in ("Lifestyle_Activities", "Lifestyle Activities", "LifestyleActivities"):
        if cand in df.columns:
            la_col = cand if cand in rename_map.values() else cand
    # after renaming, column will be with underscore
    if "Lifestyle_Activities" in df.columns:
        df["Lifestyle_Activities"] = df["Lifestyle_Activities"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    # Ensure numeric conversions for numeric-looking columns
    for col in ["Therapy_Hours", "Initial_Health_Score", "Average_Sleep_Hours", "Follow-Up_Sessions", "Follow_Up_Sessions", "Follow-Up_Sessions"]:
        # handle both underscore and hyphen forms
        if col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            except Exception:
                pass

    # Create therapy_per_followup = Therapy_Hours / (Follow_Up_Sessions + 1)
    # find follow-up column name (several possibilities)
    follow_cols = [c for c in df.columns if "Follow" in c]
    if follow_cols and "Therapy_Hours" in df.columns:
        fcol = follow_cols[0]
        df["therapy_per_followup"] = df["Therapy_Hours"] / (df[fcol].fillna(0) + 1)

    # initial health squared
    if "Initial_Health_Score" in df.columns:
        df["initial_health_sq"] = df["Initial_Health_Score"] ** 2

    return df, id_series


def compute_and_save_correlations(df: pd.DataFrame, target_col: str, out_dir: Path, column_to_expression: dict = None):
    # compute Pearson correlations for numeric columns
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] == 0:
        print("No numeric columns found for correlation computation.")
        return

    # Compute full correlation matrix
    corr = num.corr(method='pearson')
    out_dir.mkdir(parents=True, exist_ok=True)
    corr_path = out_dir / 'correlations.csv'
    corr.to_csv(corr_path)

    # also save a compact JSON (dict of dicts)
    try:
        corr.to_json(out_dir / 'correlations.json')
    except Exception:
        pass
    print(f"Saved correlations to {corr_path}")

    # Create bar plot for feature-target correlations
    if target_col in num.columns:
        # Get correlations with target (keep actual values, not absolute)
        target_corrs = corr[target_col].drop(target_col)  # Remove self-correlation

        # Create mapping from feature names to expressions for better labels
        feature_name_to_expression = {}
        if column_to_expression:
            feature_name_to_expression = column_to_expression.copy()
        else:
            # Fallback: use column names as labels
            for col in target_corrs.index:
                feature_name_to_expression[col] = col

        # Sort by correlation value (descending, so strongest positive at top)
        target_corrs = target_corrs.sort_values(ascending=False)

        # Create the plot
        plt.figure(figsize=(12, max(8, len(target_corrs) * 0.3)))
        colors = ['green' if x > 0 else 'red' for x in target_corrs.values]
        plt.barh(range(len(target_corrs)), target_corrs.values, color=colors, alpha=0.6)

        # Use expressions as labels if available, otherwise use column names
        labels = [feature_name_to_expression.get(idx, idx) for idx in target_corrs.index]
        plt.yticks(range(len(target_corrs)), labels, fontsize=8)
        plt.xlabel('Correlation with Target', fontsize=10)
        plt.title(f'Feature Correlations with {target_col}', fontsize=12)
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.tight_layout()

        # Save the plot
        plot_path = out_dir / 'correlation_barplot.png'
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"Saved correlation bar plot to {plot_path}")
    else:
        print(f"Target column '{target_col}' not found in numeric columns for correlation plotting.")


def train_and_cv(df: pd.DataFrame, target_col: str, n_splits: int = 10, trials: int = 5, optimize: bool = True, output_dir: str = "."):
    if not XGBOOST_AVAILABLE:
        print("ERROR: XGBoost is not installed. Cannot proceed with training.")
        return
    
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(float).values

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X)
    preprocessor.fit(X)

    def objective(trial: optuna.trial.Trial):
        # Hyperparameters for XGBoost
        n_estimators = trial.suggest_int("n_estimators", 50, 500)
        max_depth = trial.suggest_int("max_depth", 1, 10)
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        subsample = trial.suggest_float("subsample", 0.6, 1.0)
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        
        model = Pipeline([
            ("preproc", preprocessor),
            ("xgb", xgb.XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                random_state=42,
                n_jobs=-1
            )),
        ])

        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        rmses = []
        for tr_idx, val_idx in cv.split(X):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]
            model.fit(X_tr, y_tr)
            pred = model.predict(X_val)
            # compute RMSE in a version-compatible way
            rmses.append(float(np.sqrt(mean_squared_error(y_val, pred))))
        return float(np.mean(rmses))

    best_params = {
        "n_estimators": DEFAULT_N_ESTIMATORS,
        "max_depth": DEFAULT_MAX_DEPTH,
        "learning_rate": DEFAULT_LEARNING_RATE,
        "subsample": DEFAULT_SUBSAMPLE,
        "colsample_bytree": DEFAULT_COLSAMPLE_BYTREE
    }
    total_trials_completed = 0
    if optimize:
        # Use persistent SQLite database for study storage
        study_db_path = Path(output_dir) / "optuna_study.db"
        storage = f"sqlite:///{study_db_path}"
        
        # Check if study already exists (continue optimization) or create new
        try:
            study = optuna.load_study(study_name="xgb_study", storage=storage)
            existing_trials = len(study.trials)
            print(f"📂 Loaded existing study with {existing_trials} trials from {study_db_path}")
            print(f"🔄 Continuing optimization with {trials} additional trials...\n")
        except KeyError:
            # Study doesn't exist, create new one
            study = optuna.create_study(
                study_name="xgb_study",
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=42),
                storage=storage
            )
            print(f"📝 Created new study database at {study_db_path}\n")
        
        study.optimize(objective, n_trials=trials)
        best_params = study.best_params
        total_trials_completed = len(study.trials)
        print(f"\n✅ Optimization complete! Total trials across all runs: {total_trials_completed}")
        print(f"   Best RMSE: {study.best_value:.6f}")
        print(f"   Best params: {best_params}\n")

    # Final OOF training with best params
    oof_preds = np.zeros(len(X))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold = 0
    rmses = []
    for tr_idx, val_idx in cv.split(X):
        fold += 1
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        model = Pipeline([
            ("preproc", preprocessor),
            ("xgb", xgb.XGBRegressor(
                n_estimators=best_params.get("n_estimators", DEFAULT_N_ESTIMATORS),
                max_depth=best_params.get("max_depth", DEFAULT_MAX_DEPTH),
                learning_rate=best_params.get("learning_rate", DEFAULT_LEARNING_RATE),
                subsample=best_params.get("subsample", DEFAULT_SUBSAMPLE),
                colsample_bytree=best_params.get("colsample_bytree", DEFAULT_COLSAMPLE_BYTREE),
                random_state=42,
                n_jobs=-1
            )),
        ])
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        oof_preds[val_idx] = preds
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        rmses.append(rmse)
        print(f"Fold {fold} RMSE: {rmse:.6f}")

    mean_rmse = float(np.mean(rmses))
    print(f"CV mean RMSE: {mean_rmse:.6f}")

    # save outputs
    os.makedirs(output_dir, exist_ok=True)
    oof_df = pd.DataFrame({"oof_pred": oof_preds})
    oof_df.to_csv(os.path.join(output_dir, "oof_predictions.csv"), index=False)

    report = {
        "cv_rmse_mean": mean_rmse,
        "cv_rmse_folds": [float(x) for x in rmses],
        "best_params": best_params,
        "total_trials": total_trials_completed,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
    }
    with open(os.path.join(output_dir, "cv_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"Saved OOF predictions to {os.path.join(output_dir, 'oof_predictions.csv')}")
    print(f"Saved CV report to {os.path.join(output_dir, 'cv_report.json')}")


if __name__ == "__main__":
    if not XGBOOST_AVAILABLE:
        print("ERROR: Please install XGBoost before running this script: pip install xgboost")
        sys.exit(1)
    
    # 0) Check if feature configuration has changed
    features_changed, cached_report, action_type = check_feature_config_changed(FEATURE_CONFIG, OUT_DIR)
    user_action = prompt_user_action(features_changed, cached_report, action_type)
    
    # Handle user choice
    if user_action == "fresh":
        # Delete old results and start fresh
        import shutil
        if OUT_DIR.exists():
            shutil.rmtree(OUT_DIR)
            print(f"🗑️  Deleted old results from {OUT_DIR}\n")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data from the hard-coded path
    print(f"Loading data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    # Domain-specific preprocessing for train
    df, _ = domain_preprocessing(df)

    # Determine target column early (needed for correlation sorting)
    # Note: domain_preprocessing renames columns by replacing spaces with underscores.
    if TARGET_COLUMN:
        # prefer exact match, then underscore variant, otherwise fallback to auto-detect
        if TARGET_COLUMN in df.columns:
            target_col_for_sorting = TARGET_COLUMN
        elif TARGET_COLUMN.replace(" ", "_") in df.columns:
            target_col_for_sorting = TARGET_COLUMN.replace(" ", "_")
        else:
            target_col_for_sorting = infer_target_column(df)
    else:
        target_col_for_sorting = infer_target_column(df)

    # Apply configured feature engineering with automatic correlation sorting
    # Returns (df_with_features, list_of_created_feature_names, column_to_expression_mapping)
    df, created_features, column_to_expression = apply_feature_config(
        df, FEATURE_CONFIG, target_column=target_col_for_sorting, sort_by_correlation=True
    )

    # STRICT MODE: Keep only features listed in feature_config.json
    # Filter df to only include the created features (and target)
    if created_features:
        print(f"\n=== STRICT MODE: Using only {len(created_features)} features from feature_config.json ===")
        print(f"Features: {created_features}\n")
        # Keep only created features + target column
        cols_to_keep = created_features.copy()
        if target_col_for_sorting and target_col_for_sorting in df.columns:
            cols_to_keep.append(target_col_for_sorting)
        df = df[cols_to_keep]
    else:
        print("\n=== WARNING: No features created from feature_config.json; using all columns ===\n")

    # Use the target column we determined earlier
    target_col = target_col_for_sorting
    print(f"Using target column: {target_col}")

    # ensure numeric target
    df[target_col] = pd.to_numeric(df[target_col], errors='raise')

    # Compute and save correlations for the training features (now that we know the target)
    compute_and_save_correlations(df, target_col, OUT_DIR, column_to_expression)

    # Handle cached parameters option
    if user_action == "cached":
        print("="*70)
        print("Using cached best parameters (skipping optimization)...")
        print("="*70 + "\n")
        
        # Prepare X and y
        X_full = df.drop(columns=[target_col])
        y_full = df[target_col].astype(float).values
        
        # Build preprocessor from full training data
        preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_full)
        
        # Use cached parameters
        best_params = cached_report.get("best_params", {})
        params_to_use = {
            "n_estimators": best_params.get("n_estimators", DEFAULT_N_ESTIMATORS),
            "max_depth": best_params.get("max_depth", DEFAULT_MAX_DEPTH),
            "learning_rate": best_params.get("learning_rate", DEFAULT_LEARNING_RATE),
            "subsample": best_params.get("subsample", DEFAULT_SUBSAMPLE),
            "colsample_bytree": best_params.get("colsample_bytree", DEFAULT_COLSAMPLE_BYTREE)
        }
        
        # Perform cross-validation with cached params
        from sklearn.model_selection import cross_val_score, KFold
        model = Pipeline([
            ("preproc", preprocessor),
            ("xgb", xgb.XGBRegressor(
                n_estimators=params_to_use["n_estimators"],
                max_depth=params_to_use["max_depth"],
                learning_rate=params_to_use["learning_rate"],
                subsample=params_to_use["subsample"],
                colsample_bytree=params_to_use["colsample_bytree"],
                random_state=42,
                n_jobs=-1
            )),
        ])
        
        cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_full, y_full, cv=cv, scoring='neg_root_mean_squared_error', n_jobs=-1)
        cv_rmse_scores = -cv_scores
        
        print(f"Cross-validation RMSE (cached params): {cv_rmse_scores.mean():.6f} ± {cv_rmse_scores.std():.6f}")
        print(f"Best parameters (cached): {best_params}\n")
        
        # Save feature hash for next run
        save_feature_hash(FEATURE_CONFIG, OUT_DIR)
        
        print("✅ Cached parameters validated successfully.\n")
    else:
        # Run CV and Optuna tuning (produces OOF predictions)
        train_and_cv(df, target_col, n_splits=N_SPLITS, trials=OPTUNA_TRIALS, optimize=USE_OPTUNA, output_dir=str(OUT_DIR))
        
        # Save feature hash after optimization
        save_feature_hash(FEATURE_CONFIG, OUT_DIR)

    # Train final model on full training data with best params and predict on test set
    # Prepare training X and y
    X_full = df.drop(columns=[target_col])
    y_full = df[target_col].astype(float).values

    # Build preprocessor from full training data
    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_full)
    preprocessor.fit(X_full)

    # Determine params to use (either from last saved report or defaults)
    params_to_use = {
        "n_estimators": DEFAULT_N_ESTIMATORS,
        "max_depth": DEFAULT_MAX_DEPTH,
        "learning_rate": DEFAULT_LEARNING_RATE,
        "subsample": DEFAULT_SUBSAMPLE,
        "colsample_bytree": DEFAULT_COLSAMPLE_BYTREE
    }
    report_path = OUT_DIR / "cv_report.json"
    try:
        if report_path.exists():
            with open(report_path, "r") as f:
                rep = json.load(f)
                if "best_params" in rep:
                    params_to_use.update(rep["best_params"])
    except Exception:
        pass

    print(f"Training final model with params={params_to_use}")
    final_model = Pipeline([
        ("preproc", preprocessor),
        ("xgb", xgb.XGBRegressor(
            n_estimators=params_to_use["n_estimators"],
            max_depth=params_to_use["max_depth"],
            learning_rate=params_to_use["learning_rate"],
            subsample=params_to_use["subsample"],
            colsample_bytree=params_to_use["colsample_bytree"],
            random_state=42,
            n_jobs=-1
        )),
    ])
    final_model.fit(X_full, y_full)

    # Load test set and apply same domain preprocessing
    test_path = Path(__file__).resolve().parents[2] / "Patient-Recovery-Prediction-Challenge" / "test.csv"
    print(f"Loading test data from: {test_path}")
    if test_path.exists():
        test_df = pd.read_csv(test_path)
        test_df_proc, test_ids = domain_preprocessing(test_df)

        # Apply the same configured feature engineering to test set
        test_df_proc, test_created_features, _ = apply_feature_config(test_df_proc, FEATURE_CONFIG)

        # STRICT MODE: Keep only the same features used in training
        if created_features:
            # Filter test to only include features that were in training
            available_features = [f for f in created_features if f in test_df_proc.columns]
            if len(available_features) < len(created_features):
                missing = set(created_features) - set(available_features)
                print(f"WARNING: Missing features in test set: {missing}")
            test_df_proc = test_df_proc[available_features]

        # Predict
        preds = final_model.predict(test_df_proc)

        # Save raw test predictions
        os.makedirs(OUT_DIR, exist_ok=True)
        test_out = pd.DataFrame({"Id": test_ids if test_ids is not None else range(1, len(preds) + 1),
                                 "Recovery Index": preds})
        test_out.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)
        print(f"Saved test predictions to {os.path.join(OUT_DIR, 'test_predictions.csv')}")

        # Create submission matching sample_submission.csv format (Id,Recovery Index)
        submission_path = os.path.join(OUT_DIR, "submission.csv")
        test_out.to_csv(submission_path, index=False)
        print(f"Saved submission to {submission_path}")
        
        # Also save to SubmissionFiles folder for easy access
        submission_files_dir = Path(__file__).resolve().parents[2] / "SubmissionFiles"
        submission_files_dir.mkdir(parents=True, exist_ok=True)
        centralized_submission_path = submission_files_dir / "XGBoost_submission.csv"
        test_out.to_csv(centralized_submission_path, index=False)
        print(f"Saved submission to {centralized_submission_path}")
    else:
        print(f"Test file not found at {test_path}; skipping test prediction.")
