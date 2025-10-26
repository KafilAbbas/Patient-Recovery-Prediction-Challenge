"""
Quick fix script to update all remaining meta-learners with:
1. Correct column names (Id, Recovery Index)
2. Length handling for OOF/test predictions
3. 5 trials for smoke testing
"""
import re
from pathlib import Path

meta_root = Path(r"c:\Users\kafil\Desktop\College_stuff\Semester\7Th_sem\ML\Project 1 ithinkso\MetaLearner")

# Models to fix
models_to_fix = ['LassoRegression', 'XGBoost', 'RandomForest', 'GradientBoosting']

for model in models_to_fix:
    train_file = meta_root / model / "train.py"
    
    if not train_file.exists():
        print(f"Skipping {model} - file not found")
        continue
    
    print(f"Fixing {model}...")
    
    with open(train_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Fix 1: Update n_trials to 5
    content = re.sub(r"n_trials = \d+", "n_trials = 5  # Smoke test", content)
    
    # Fix 2: Update load_oof_predictions function
    old_oof_start = "def load_oof_predictions():\n    \"\"\"Load and merge all OOF predictions from base models\"\"\"\n    print(\"Loading OOF predictions...\")\n    \n    oof_files = list(OOF_DIR.glob(\"*_oof.csv\"))\n    if not oof_files:\n        raise FileNotFoundError(f\"No OOF predictions found in {OOF_DIR}. Run collect_oof.py first!\")\n    \n    train_df = pd.read_csv(TRAIN_PATH)\n    actual_df = train_df[['Patient_ID', 'Recovery_Time']].copy()"
    
    new_oof_start = """def load_oof_predictions():
    \"\"\"Load and merge all OOF predictions from base models\"\"\"
    print("Loading OOF predictions...")
    
    oof_files = sorted(list(OOF_DIR.glob("*_oof.csv")))
    if not oof_files:
        raise FileNotFoundError(f"No OOF predictions found in {OOF_DIR}. Run collect_oof.py first!")
    
    train_df = pd.read_csv(TRAIN_PATH)
    # Use correct column names: 'Id' and 'Recovery Index'
    actual_df = train_df[['Id', 'Recovery Index']].copy()
    actual_df = actual_df.rename(columns={'Id': 'Patient_ID', 'Recovery Index': 'Recovery_Time'})"""
    
    content = content.replace(old_oof_start, new_oof_start)
    
    # Fix 3: Update OOF loading logic with length handling
    old_oof_merge = """        if 'Recovery_Time_Predicted' in oof_df.columns:
            oof_df = oof_df.rename(columns={'Recovery_Time_Predicted': model_name})
        elif 'prediction' in oof_df.columns:
            oof_df = oof_df.rename(columns={'prediction': model_name})
        
        meta_features = meta_features.merge(
            oof_df[['Patient_ID', model_name]], 
            on='Patient_ID', 
            how='left'
        )
        print(f"  ✓ Loaded {model_name}")"""
    
    new_oof_merge = """        # OOF predictions don't have Patient_ID, just add them by index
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
            print(f"  ⚠ {model_name}: Trimming OOF predictions from {len(pred_values)} to {len(meta_features)} rows")
            pred_values = pred_values[:len(meta_features)]
        elif len(pred_values) < len(meta_features):
            raise ValueError(f"{model_name}: OOF predictions ({len(pred_values)}) < train data ({len(meta_features)})")
        
        meta_features[model_name] = pred_values
        print(f"  ✓ Loaded {model_name}")"""
    
    content = content.replace(old_oof_merge, new_oof_merge)
    
    # Fix 4: Update load_test_predictions function
    old_test_start = "def load_test_predictions():\n    \"\"\"Load test predictions from all base models\"\"\"\n    print(\"\\nLoading test predictions...\")\n    \n    test_df = pd.read_csv(TEST_PATH)\n    test_meta = test_df[['Patient_ID']].copy()\n    \n    oof_files = list(OOF_DIR.glob(\"*_oof.csv\"))"
    
    new_test_start = """def load_test_predictions():
    \"\"\"Load test predictions from all base models\"\"\"
    print("\\nLoading test predictions...")
    
    test_df = pd.read_csv(TEST_PATH)
    # Use correct column name: 'Id'
    test_meta = test_df[['Id']].copy()
    test_meta = test_meta.rename(columns={'Id': 'Patient_ID'})
    
    oof_files = sorted(list(OOF_DIR.glob("*_oof.csv")))"""
    
    content = content.replace(old_test_start, new_test_start)
    
    # Fix 5: Update test prediction loading with length handling
    old_test_merge = """                if 'Recovery_Time' in sub_df.columns:
                    sub_df = sub_df.rename(columns={'Recovery_Time': model_name})
                elif 'Recovery_Time_Predicted' in sub_df.columns:
                    sub_df = sub_df.rename(columns={'Recovery_Time_Predicted': model_name})
                
                test_meta = test_meta.merge(
                    sub_df[['Patient_ID', model_name]],
                    on='Patient_ID',
                    how='left'
                )
                print(f"  ✓ Loaded {model_name}")
                break"""
    
    new_test_merge = """                # Get prediction column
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
                    print(f"  ⚠ {model_name}: Trimming test predictions from {len(pred_values)} to {len(test_meta)} rows")
                    pred_values = pred_values[:len(test_meta)]
                elif len(pred_values) < len(test_meta):
                    raise ValueError(f"{model_name}: Test predictions ({len(pred_values)}) < test data ({len(test_meta)})")
                
                test_meta[model_name] = pred_values
                print(f"  ✓ Loaded {model_name}")
                found = True
                break"""
    
    content = content.replace(old_test_merge, new_test_merge)
    
    # Fix 6: Update submission format (both occurrences)
    content = re.sub(
        r"submission = pd\.DataFrame\(\{\s*'Patient_ID': test_meta\['Patient_ID'\],\s*'Recovery_Time': test_pred\s*\}\)",
        "submission = pd.DataFrame({\n        'Id': test_meta['Patient_ID'],\n        'Recovery Index': test_pred\n    })",
        content
    )
    
    # Save fixed content
    with open(train_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"  ✓ Fixed {model}")

print("\n✓ All meta-learners updated!")
