import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# Make plots look nicer
plt.style.use('seaborn-v0_8-darkgrid')

def safe_numeric(s):
    return pd.to_numeric(s, errors='coerce')


def main():
    base = Path(__file__).parent
    submissions_dir = base / 'SubmissionFiles'
    if not submissions_dir.exists() or not submissions_dir.is_dir():
        print('SubmissionFiles directory not found at', submissions_dir)
        sys.exit(2)

    truth_path = base / 'ActualValues.csv'
    if not truth_path.exists():
        print('Ground truth file not found at', truth_path)
        sys.exit(3)

    truth = pd.read_csv(truth_path)
    
    # Detect value column in truth
    truth_value_cols = [c for c in truth.columns if c.lower() != 'id']
    if not truth_value_cols:
        print('No value column found in ground truth')
        sys.exit(4)
    truth_col = truth_value_cols[0]
    
    # Prepare truth data
    truth_data = truth[['Id', truth_col]].copy()
    truth_data[truth_col] = safe_numeric(truth_data[truth_col])
    truth_data = truth_data.dropna()
    
    # Collect all submission predictions
    submissions = []
    for csv_path in sorted(submissions_dir.glob('*.csv')):
        pred = pd.read_csv(csv_path)
        pred_value_cols = [c for c in pred.columns if c.lower() != 'id']
        if not pred_value_cols:
            continue
        pred_col = pred_value_cols[0]
        
        # Merge with truth to align Ids
        merged = pd.merge(truth_data[['Id', truth_col]], 
                         pred[['Id', pred_col]], 
                         on='Id', how='inner', 
                         suffixes=('_truth', '_pred'))
        
        if truth_col == pred_col:
            truth_col_name = f"{truth_col}_truth"
            pred_col_name = f"{pred_col}_pred"
        else:
            truth_col_name = truth_col
            pred_col_name = pred_col
            
        merged[pred_col_name] = safe_numeric(merged[pred_col_name])
        merged = merged.dropna()
        
        submissions.append({
            'name': csv_path.stem.replace('submission_', ''),
            'data': merged,
            'truth_col': truth_col_name,
            'pred_col': pred_col_name
        })
    
    if not submissions:
        print('No valid submission CSVs found')
        sys.exit(5)
    
    # Create output directory for individual plots
    output_dir = base / 'predicted_vs_actual_plots'
    output_dir.mkdir(exist_ok=True)
    
    # Create individual plots for each submission
    print('\nGenerating individual plots for each submission...')
    for idx, sub in enumerate(submissions):
        fig, ax = plt.subplots(figsize=(10, 10))
        
        data = sub['data']
        truth_col_name = sub['truth_col']
        pred_col_name = sub['pred_col']
        
        y_true = data[truth_col_name].values
        y_pred = data[pred_col_name].values
        
        # Calculate metrics
        rmse_val = np.sqrt(np.mean((y_true - y_pred)**2))
        r2_val = r2_score(y_true, y_pred)
        
        # Scatter plot with small dots
        ax.scatter(y_true, y_pred, alpha=0.6, s=8, c='#1f77b4', edgecolors='white', linewidth=0.3)
        
        # Add perfect prediction line (45 degree line)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 
                'r--', linewidth=2, alpha=0.7, label='Perfect Prediction')
        
        # Add best fit line
        z = np.polyfit(y_true, y_pred, 1)
        p = np.poly1d(z)
        ax.plot(y_true, p(y_true), "g-", linewidth=1.5, alpha=0.5, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')
        
        ax.set_xlabel('Actual Value (ActualValues)', fontsize=12)
        ax.set_ylabel('Predicted Value', fontsize=12)
        ax.set_title(f'{sub["name"]}\nRMSE: {rmse_val:.4f} | R²: {r2_val:.4f}', 
                    fontsize=14, fontweight='bold')
        
        # Make it square for better visualization
        ax.set_aspect('equal', adjustable='box')
        
        # Add grid
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=10)
        
        plt.tight_layout()
        
        # Save individual plot
        out_png_individual = output_dir / f'{sub["name"]}_predicted_vs_actual.png'
        fig.savefig(out_png_individual, dpi=300, bbox_inches='tight')
        print(f'  Saved: {out_png_individual.name}')
        plt.close(fig)
    
    print(f'\nAll individual plots saved to: {output_dir}')
    
    # Create one large overlay plot with all submissions
    fig2, ax2 = plt.subplots(figsize=(12, 12))
    
    # Get colors for each submission
    colors = plt.cm.tab10(np.linspace(0, 1, len(submissions)))
    
    # Get overall min/max for the diagonal line
    all_true = []
    all_pred = []
    
    for idx, sub in enumerate(submissions):
        data = sub['data']
        truth_col_name = sub['truth_col']
        pred_col_name = sub['pred_col']
        
        y_true = data[truth_col_name].values
        y_pred = data[pred_col_name].values
        
        all_true.extend(y_true)
        all_pred.extend(y_pred)
        
        # Plot with different colors and small dots
        ax2.scatter(y_true, y_pred, alpha=0.5, s=10, c=[colors[idx]], 
                   label=sub['name'], edgecolors='white', linewidth=0.2)
    
    # Add perfect prediction line
    min_val = min(min(all_true), min(all_pred))
    max_val = max(max(all_true), max(all_pred))
    ax2.plot([min_val, max_val], [min_val, max_val], 
            'r--', linewidth=3, alpha=0.8, label='Perfect Prediction', zorder=1000)
    
    ax2.set_xlabel('Actual Value (ActualValues)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Predicted Value', fontsize=12, fontweight='bold')
    ax2.set_title('All Submissions: Predicted vs Actual Values Overlay (20% Holdout)', 
                 fontsize=14, fontweight='bold', pad=15)
    
    ax2.set_aspect('equal', adjustable='box')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left', fontsize=9, ncol=2)
    
    plt.tight_layout()
    
    out_png_overlay = base / 'predicted_vs_actual_overlay_actualvalues.png'
    fig2.savefig(out_png_overlay, dpi=300, bbox_inches='tight')
    print(f'Saved overlay plot to {out_png_overlay}')


if __name__ == '__main__':
    main()
