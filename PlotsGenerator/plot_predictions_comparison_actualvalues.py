import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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
    
    # Prepare truth data (sort by Id for consistent plotting)
    truth_data = truth[['Id', truth_col]].copy()
    truth_data[truth_col] = safe_numeric(truth_data[truth_col])
    truth_data = truth_data.sort_values('Id').reset_index(drop=True)
    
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
            pred_col_name = f"{pred_col}_pred"
        else:
            pred_col_name = pred_col
            
        merged[pred_col_name] = safe_numeric(merged[pred_col_name])
        merged = merged.sort_values('Id').reset_index(drop=True)
        
        submissions.append({
            'name': csv_path.stem.replace('submission_', ''),
            'data': merged,
            'pred_col': pred_col_name
        })
    
    if not submissions:
        print('No valid submission CSVs found')
        sys.exit(5)
    
    # Determine truth column name after merge
    if truth_col == submissions[0]['data'].columns[1]:
        truth_col_name = truth_col
    else:
        truth_col_name = f"{truth_col}_truth" if f"{truth_col}_truth" in submissions[0]['data'].columns else truth_col
    
    # Create figure with subplots for each submission
    n_submissions = len(submissions)
    n_cols = 2
    n_rows = (n_submissions + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # Color scheme: truth in dark blue, predictions in orange/red tones
    truth_color = '#1f77b4'  # Blue
    pred_color = '#ff7f0e'   # Orange
    
    for idx, sub in enumerate(submissions):
        ax = axes[idx]
        data = sub['data']
        pred_col = sub['pred_col']
        
        # Get x-axis (just index for cleaner plotting)
        x = np.arange(len(data))
        
        y_true = data[truth_col_name].values
        y_pred = data[pred_col].values
        
        # Plot truth as points only
        ax.plot(x, y_true, color=truth_color, linewidth=0, 
                marker='o', markersize=3, alpha=0.7, label='Actual (ActualValues)')
        
        # Plot predictions as points only
        ax.plot(x, y_pred, color=pred_color, linewidth=0, 
                marker='x', markersize=4, alpha=0.8, label='Prediction')
        
        # Fill between to highlight differences
        # Add shading to show over/under prediction
        ax.fill_between(x, y_true, y_pred, 
                        where=(y_pred >= y_true), 
                        alpha=0.3, color='red', 
                        label='Overprediction',
                        interpolate=True)
        ax.fill_between(x, y_true, y_pred, 
                        where=(y_pred < y_true), 
                        alpha=0.3, color='green', 
                        label='Underprediction',
                        interpolate=True)
        
        # Calculate RMSE for title
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        if mask.sum() > 0:
            rmse_val = np.sqrt(np.mean((y_true[mask] - y_pred[mask])**2))
            ax.set_title(f'{sub["name"]}\nRMSE: {rmse_val:.4f}', fontsize=11, fontweight='bold')
        else:
            ax.set_title(f'{sub["name"]}', fontsize=11, fontweight='bold')
        
        ax.set_xlabel('Data Point Index (sorted by Id)', fontsize=9)
        ax.set_ylabel('Recovery Index', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Add legend only to first subplot to avoid clutter
        if idx == 0:
            ax.legend(loc='best', fontsize=8)
        
        # Set y-axis limits to be consistent across all subplots for easier comparison
        ax.set_ylim([np.nanmin(y_true) - 2, np.nanmax(y_true) + 2])
    
    # Hide empty subplots
    for idx in range(n_submissions, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Prediction Comparison: All Submissions vs Actual Values (20% Holdout)\n' + 
                 'Red shading = Overprediction | Green shading = Underprediction',
                 fontsize=14, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    out_png = base / 'predictions_comparison_actualvalues.png'
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    print(f'Saved comparison plot to {out_png}')
    
    # Also create a single overlay plot with all submissions on one chart
    fig2, ax2 = plt.subplots(figsize=(16, 8))
    
    # Plot actual values prominently
    x = np.arange(len(submissions[0]['data']))
    y_true = submissions[0]['data'][truth_col_name].values
    
    ax2.plot(x, y_true, color='black', linewidth=3, 
            marker='o', markersize=4, alpha=0.9, label='Actual (ActualValues)', zorder=100)
    
    # Plot all predictions with different colors
    colors = plt.cm.tab10(np.linspace(0, 1, len(submissions)))
    
    for idx, sub in enumerate(submissions):
        data = sub['data']
        pred_col = sub['pred_col']
        y_pred = data[pred_col].values
        
        ax2.plot(x, y_pred, color=colors[idx], linewidth=1.5, 
                alpha=0.6, label=sub['name'], linestyle='--')
    
    ax2.set_xlabel('Data Point Index (sorted by Id)', fontsize=12)
    ax2.set_ylabel('Recovery Index', fontsize=12)
    ax2.set_title('All Predictions Overlay vs Actual Values (20% Holdout)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=9, ncol=2)
    
    plt.tight_layout()
    
    out_png_overlay = base / 'predictions_overlay_actualvalues.png'
    fig2.savefig(out_png_overlay, dpi=300, bbox_inches='tight')
    print(f'Saved overlay plot to {out_png_overlay}')


if __name__ == '__main__':
    main()
