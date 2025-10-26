"""
Generate test_test.csv from train.csv using 20% split with 5-fold CV preparation
"""
import pandas as pd
from sklearn.model_selection import train_test_split

# Load training data
print("Loading train.csv...")
train_df = pd.read_csv('train.csv')
print(f"Original train.csv shape: {train_df.shape}")

# Split: 80% remains as train, 20% becomes test_test
# Using stratification on Recovery_Time if it's the target (or remove stratify if continuous)
# Assuming 'Recovery_Time' is the target column - adjust if different
target_col = 'Recovery_Time'

if target_col in train_df.columns:
    # For regression, we can't use stratify directly, so just random split
    train_new, test_test = train_test_split(
        train_df, 
        test_size=0.20, 
        random_state=42,
        shuffle=True
    )
else:
    # If no target column found, just split randomly
    train_new, test_test = train_test_split(
        train_df, 
        test_size=0.20, 
        random_state=42,
        shuffle=True
    )

# Save the new files
print(f"\nNew train.csv shape: {train_new.shape} (80%)")
print(f"New test_test.csv shape: {test_test.shape} (20%)")

# Save train_new back to train.csv (backup original first!)
train_df.to_csv('train_backup.csv', index=False)
print("\n✓ Backed up original train.csv to train_backup.csv")

train_new.to_csv('train.csv', index=False)
print("✓ Saved new train.csv (80% of original)")

test_test.to_csv('test_test.csv', index=False)
print("✓ Saved test_test.csv (20% of original)")

print("\n" + "="*60)
print("SUMMARY:")
print("="*60)
print(f"Original train.csv: {train_df.shape[0]} rows")
print(f"New train.csv: {train_new.shape[0]} rows (80%)")
print(f"New test_test.csv: {test_test.shape[0]} rows (20%)")
print("\n5-Fold CV Note: You can now use the new train.csv for 5-fold CV")
print("and evaluate final performance on test_test.csv")
print("="*60)
