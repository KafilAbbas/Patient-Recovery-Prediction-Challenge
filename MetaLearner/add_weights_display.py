"""
Add weight display to all meta-learners
"""
from pathlib import Path
import re

meta_root = Path(r"c:\Users\kafil\Desktop\College_stuff\Semester\7Th_sem\ML\Project 1 ithinkso\MetaLearner")

# Models to update with weight display
models = {
    'LassoRegression': 'Lasso',
    'XGBoost': 'XGBRegressor',
    'RandomForest': 'RandomForestRegressor',
    'GradientBoosting': 'GradientBoostingRegressor'
}

weight_display_code = '''
    # Display learned weights for each base model
    print("\\n" + "="*60)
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
    
    if hasattr(final_model, 'intercept_'):
        print(f"  {'Intercept':20s}: {final_model.intercept_:+.6f}")
        report['intercept'] = float(final_model.intercept_)
    
    # Save weights to report
    report['weights'] = weight_info_sorted
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\\nUpdated report with {weight_label.lower()}s: {report_path}")
'''

for model_name, model_class in models.items():
    train_file = meta_root / model_name / "train.py"
    
    if not train_file.exists():
        print(f"Skipping {model_name} - file not found")
        continue
    
    print(f"Adding weight display to {model_name}...")
    
    with open(train_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find the section where we train final model and save report
    # Pattern: after report is saved, before loading test data
    
    # For Lasso
    if model_name == 'LassoRegression':
        old_pattern = r"(    report_path = OUTPUT_DIR / \"cv_report\.json\"\s+with open\(report_path, 'w'\) as f:\s+json\.dump\(report, f, indent=2\)\s+print\(f\"\\nSaved report to \{report_path\}\"\s+# Train final model\s+print\(\"\\nTraining final model on all data\.\.\.\"\)\s+final_model = Lasso\(\*\*best_params\)\s+final_model\.fit\(X, y\))"
        new_pattern = r"\1" + weight_display_code
        content = re.sub(old_pattern, new_pattern, content, flags=re.MULTILINE | re.DOTALL)
    
    # For tree models (XGBoost, RandomForest, GradientBoosting)
    else:
        # Find: print final model training -> fit -> then add weight display before test loading
        old_pattern = r"(    print\(\"\\nTraining final model\.\.\.\"\)\s+final_model = " + model_class + r"\(\*\*best_params\)\s+final_model\.fit\(X, y\)\s+)(    test_meta = load_test_predictions\(\))"
        
        new_pattern = r"\1" + weight_display_code + "\n\n\\2"
        content = re.sub(old_pattern, new_pattern, content, flags=re.MULTILINE | re.DOTALL)
    
    # Save updated content
    with open(train_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"  ✓ Updated {model_name}")

print("\n✓ All meta-learners updated with weight display!")
