import json
import os
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Add Feature_Engine to path for importing
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Feature_Engine"))
from feature_engine import apply_feature_config

# Add matplotlib for correlation visualization
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter issues
import matplotlib.pyplot as plt
import seaborn as sns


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
DATA_PATH = Path(__file__).resolve().parents[2] / "Patient-Recovery-Prediction-Challenge" / "train.csv"
TARGET_COLUMN = "Recovery Index"

# FEATURE_CONFIG = Path(__file__).resolve().parents[2] / "Feature_Engine" / "feature_config.json"
FEATURE_CONFIG = Path(__file__).resolve().parent / "feature_config.json"
# Output directory (relative to this script)
OUT_DIR = Path(__file__).resolve().parent / "KNN_outputs"

# Cross-validation & Optuna settings
N_SPLITS = 10
N_FOLDS = 10
OPTUNA_TRIALS = 5  # Number of Optuna trials for hyperparameter tuning
USE_OPTUNA = True

# Default KNN hyperparameters (used if USE_OPTUNA is False)
DEFAULT_N_NEIGHBORS = 5
DEFAULT_WEIGHTS = 'uniform'
DEFAULT_P = 2  # 2 for euclidean, 1 for manhattan
DEFAULT_LEAF_SIZE = 30


def infer_target_column(df: pd.DataFrame) -> str:
    """Infer the target column name by heuristics (last column)."""
    return df.columns[-1]


def build_preprocessor(X: pd.DataFrame):
    """
    Build a ColumnTransformer for numeric and categorical columns.
    Returns: preprocessor, numeric_cols, categorical_cols
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # Impute + standardize numeric
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())  # KNN benefits from scaling
    ])

    # OneHotEncode categorical
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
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


def compute_and_save_correlations(df: pd.DataFrame, target_col: str, output_dir: Path, column_to_expression: dict):
    """
    Compute feature correlations with target and save to CSV/JSON with visualizations.
    Also creates a correlation bar plot.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all numeric columns except target
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
    
    if not feature_cols:
        print("No numeric features to compute correlations.")
        return
    
    # Compute correlations
    correlations = df[feature_cols].corrwith(df[target_col]).sort_values(ascending=False)
    
    # Create DataFrame with correlations and expressions
    corr_df = pd.DataFrame({
        'feature': correlations.index,
        'correlation': correlations.values,
        'abs_correlation': np.abs(correlations.values),
        'expression': [column_to_expression.get(feat, feat) for feat in correlations.index]
    })
    
    # Save to CSV
    csv_path = output_dir / "correlations.csv"
    corr_df.to_csv(csv_path, index=False)
    print(f"Saved correlations to {csv_path}")
    
    # Save to JSON
    json_path = output_dir / "correlations.json"
    corr_dict = corr_df.to_dict(orient='records')
    with open(json_path, 'w') as f:
        json.dump(corr_dict, f, indent=2)
    
    # Create bar plot
    plt.figure(figsize=(12, max(8, len(feature_cols) * 0.3)))
    colors = ['green' if x > 0 else 'red' for x in correlations.values]
    plt.barh(range(len(correlations)), correlations.values, color=colors, alpha=0.6)
    plt.yticks(range(len(correlations)), correlations.index, fontsize=8)
    plt.xlabel('Correlation with Target', fontsize=10)
    plt.title(f'Feature Correlations with {target_col}', fontsize=12)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    
    plot_path = output_dir / "correlation_barplot.png"
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved correlation bar plot to {plot_path}")


def train_and_cv(df: pd.DataFrame, target_col: str, n_splits=10, trials=100, optimize=True, output_dir=str):
    """Train KNN with cross-validation and optional Optuna tuning."""
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(float).values

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X)
    preprocessor.fit(X)

    def objective(trial: optuna.trial.Trial):
        # Hyperparameters for KNN
        n_neighbors = trial.suggest_int("n_neighbors", 3, 50)
        weights = trial.suggest_categorical("weights", ["uniform", "distance"])
        p = trial.suggest_int("p", 1, 2)  # 1=manhattan, 2=euclidean
        leaf_size = trial.suggest_int("leaf_size", 10, 50)
        
        model = Pipeline([
            ("preproc", preprocessor),
            ("knn", KNeighborsRegressor(
                n_neighbors=n_neighbors,
                weights=weights,
                p=p,
                leaf_size=leaf_size,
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
        "n_neighbors": DEFAULT_N_NEIGHBORS,
        "weights": DEFAULT_WEIGHTS,
        "p": DEFAULT_P,
        "leaf_size": DEFAULT_LEAF_SIZE
    }
    total_trials_completed = 0
    if optimize:
        # Use persistent SQLite database for study storage
        study_db_path = Path(output_dir) / "optuna_study.db"
        storage = f"sqlite:///{study_db_path}"
        
        # Check if study already exists (continue optimization) or create new
        try:
            study = optuna.load_study(study_name="knn_study", storage=storage)
            existing_trials = len(study.trials)
            print(f"📂 Loaded existing study with {existing_trials} trials from {study_db_path}")
            print(f"🔄 Continuing optimization with {trials} additional trials...\n")
        except KeyError:
            # Study doesn't exist, create new one
            study = optuna.create_study(
                study_name="knn_study",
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
            ("knn", KNeighborsRegressor(
                n_neighbors=best_params.get("n_neighbors", DEFAULT_N_NEIGHBORS),
                weights=best_params.get("weights", DEFAULT_WEIGHTS),
                p=best_params.get("p", DEFAULT_P),
                leaf_size=best_params.get("leaf_size", DEFAULT_LEAF_SIZE),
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
            "n_neighbors": best_params.get("n_neighbors", DEFAULT_N_NEIGHBORS),
            "weights": best_params.get("weights", DEFAULT_WEIGHTS),
            "p": best_params.get("p", DEFAULT_P),
            "leaf_size": best_params.get("leaf_size", DEFAULT_LEAF_SIZE)
        }
        
        # Validate with cross-validation
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
        cv_rmses = []
        for train_idx, val_idx in kf.split(X_full):
            X_tr, X_val = X_full.iloc[train_idx], X_full.iloc[val_idx]
            y_tr, y_val = y_full[train_idx], y_full[val_idx]
            
            model = Pipeline([
                ("preprocessor", preprocessor),
                ("knn", KNeighborsRegressor(**params_to_use, n_jobs=-1))
            ])
            model.fit(X_tr, y_tr)
            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            cv_rmses.append(rmse)
        
        mean_cv_rmse = np.mean(cv_rmses)
        std_cv_rmse = np.std(cv_rmses)
        
        print(f"\nCross-validation RMSE (cached params): {mean_cv_rmse:.6f} ± {std_cv_rmse:.6f}")
        print(f"Best parameters (cached): {params_to_use}\n")
        print("✅ Cached parameters validated successfully.\n")
        
        # Train final model
        print(f"Training final model with params={params_to_use}")
        preprocessor.fit(X_full)
        final_model = Pipeline([
            ("preprocessor", preprocessor),
            ("knn", KNeighborsRegressor(**params_to_use, n_jobs=-1))
        ])
        final_model.fit(X_full, y_full)
        
        # Save feature hash
        save_feature_hash(FEATURE_CONFIG, OUT_DIR)
    else:
        # Run CV and Optuna tuning (produces OOF predictions)
        train_and_cv(df, target_col, n_splits=N_SPLITS, trials=OPTUNA_TRIALS, optimize=USE_OPTUNA, output_dir=str(OUT_DIR))
        
        # Save feature hash after successful training
        save_feature_hash(FEATURE_CONFIG, OUT_DIR)
        
        # Train final model on full data with best params from cv_report.json
        with open(OUT_DIR / "cv_report.json", "r") as f:
            report = json.load(f)
        best_params = report["best_params"]
        
        print(f"Training final model with params={best_params}")
        X_full = df.drop(columns=[target_col])
        y_full = df[target_col].astype(float).values
        
        preprocessor, _, _ = build_preprocessor(X_full)
        preprocessor.fit(X_full)
        
        final_model = Pipeline([
            ("preprocessor", preprocessor),
            ("knn", KNeighborsRegressor(
                n_neighbors=best_params.get("n_neighbors", DEFAULT_N_NEIGHBORS),
                weights=best_params.get("weights", DEFAULT_WEIGHTS),
                p=best_params.get("p", DEFAULT_P),
                leaf_size=best_params.get("leaf_size", DEFAULT_LEAF_SIZE),
                n_jobs=-1
            ))
        ])
        final_model.fit(X_full, y_full)

    # ---------------------------
    # Predict on test set
    # ---------------------------
    test_path = DATA_PATH.parent / "test.csv"
    print(f"Loading test data from: {test_path}")
    df_test = pd.read_csv(test_path)
    df_test, id_series = domain_preprocessing(df_test)

    # Apply same feature engineering
    df_test, _, _ = apply_feature_config(df_test, FEATURE_CONFIG, target_column=None, sort_by_correlation=False)

    # Keep only the features used in training
    if created_features:
        df_test = df_test[[c for c in created_features if c in df_test.columns]]

    test_preds = final_model.predict(df_test)

    # Save test predictions
    test_pred_df = pd.DataFrame({"prediction": test_preds})
    test_pred_path = OUT_DIR / "test_predictions.csv"
    test_pred_df.to_csv(test_pred_path, index=False)
    print(f"Saved test predictions to {test_pred_path}")

    # Create submission file
    if id_series is not None:
        submission_df = pd.DataFrame({"Id": id_series, "Recovery Index": test_preds})
    else:
        submission_df = pd.DataFrame({"Recovery Index": test_preds})
    
    submission_path = OUT_DIR / "submission.csv"
    submission_df.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")
    
    # Also save to SubmissionFiles folder for easy access
    submission_files_dir = Path(__file__).resolve().parents[2] / "SubmissionFiles"
    submission_files_dir.mkdir(parents=True, exist_ok=True)
    centralized_submission_path = submission_files_dir / "KNN_submission.csv"
    submission_df.to_csv(centralized_submission_path, index=False)
    print(f"Saved submission to {centralized_submission_path}")
