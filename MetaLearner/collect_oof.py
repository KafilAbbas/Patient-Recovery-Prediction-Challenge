"""
Collect OOF predictions from all base models
"""
import shutil
from pathlib import Path

# Base models to collect from
base_models = [
    'LinearRegression',
    'RidgeRegression', 
    'LassoRegression',
    'XGBoost',
    'RandomForest',
    'GradientBoosting',
    'KNN'
]

# Paths
meta_root = Path(__file__).resolve().parent
models_root = meta_root.parent / "Models"
oof_dir = meta_root / "OOF_Predictions"
oof_dir.mkdir(exist_ok=True)

print("="*60)
print("Collecting OOF Predictions from Base Models")
print("="*60)

collected = []
missing = []

for model_name in base_models:
    # Try different possible output folder names
    possible_paths = [
        models_root / model_name / f"{model_name}_outputs" / "oof_predictions.csv",
        models_root / model_name / "output" / "oof_predictions.csv",
    ]
    
    found = False
    for source_path in possible_paths:
        if source_path.exists():
            # Copy to OOF_Predictions folder
            dest_path = oof_dir / f"{model_name}_oof.csv"
            shutil.copy2(source_path, dest_path)
            collected.append(model_name)
            print(f"✓ {model_name}: Copied from {source_path.parent.name}")
            found = True
            break
    
    if not found:
        missing.append(model_name)
        print(f"✗ {model_name}: OOF predictions not found")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"Collected: {len(collected)} models")
for model in collected:
    print(f"  ✓ {model}")

if missing:
    print(f"\nMissing: {len(missing)} models")
    for model in missing:
        print(f"  ✗ {model}")
    print("\nNote: Train the missing models first to generate OOF predictions")

print("="*60)
print(f"\nOOF predictions saved to: {oof_dir}")
print("Next step: Train a meta-learner (e.g., cd RidgeRegression && python train.py)")
