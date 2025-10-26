import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# Make plots look nicer by default
plt.style.use('seaborn-v0_8-darkgrid')

def safe_numeric(s):
    return pd.to_numeric(s, errors='coerce')


def rmse(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() == 0:
        return None
    return float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask])))


def compute_metrics_for_file(pred_path: Path, truth: pd.DataFrame):
    pred = pd.read_csv(pred_path)
    # detect value columns
    pred_value_cols = [c for c in pred.columns if c.lower() != 'id']
    truth_value_cols = [c for c in truth.columns if c.lower() != 'id']
    if not pred_value_cols or not truth_value_cols:
        return None
    pred_col = pred_value_cols[0]
    truth_col = truth_value_cols[0]
    
    # Use explicit suffixes so we can handle same-name columns reliably
    merged_all = pd.merge(truth[['Id', truth_col]], pred[['Id', pred_col]], on='Id', how='inner', suffixes=('_truth','_pred'))
    if truth_col == pred_col:
        true_col_all = f"{truth_col}_truth"
        pred_col_all = f"{pred_col}_pred"
    else:
        true_col_all = truth_col
        pred_col_all = pred_col

    rmse_all = None
    try:
        y_true_all = safe_numeric(merged_all[true_col_all]).values
        y_pred_all = safe_numeric(merged_all[pred_col_all]).values
        rmse_all = rmse(y_true_all, y_pred_all)
    except Exception:
        rmse_all = None

    return {
        'file': pred_path.name,
        'rmse_all': rmse_all,
    }


def main():
    base = Path(__file__).resolve().parents[1] 
    submissions_dir = base / 'SubmissionFiles'
    if not submissions_dir.exists() or not submissions_dir.is_dir():
        print('SubmissionFiles directory not found at', submissions_dir)
        sys.exit(2)

    truth_path = base / 'PlotsGenerator/ActualValues.csv'
    if not truth_path.exists():
        print('Ground truth file not found at', truth_path)
        sys.exit(3)

    truth = pd.read_csv(truth_path)

    results = []
    for csv in sorted(submissions_dir.glob('*.csv')):
        res = compute_metrics_for_file(csv, truth)
        if res is not None:
            results.append(res)

    if not results:
        print('No valid submission CSVs found in', submissions_dir)
        sys.exit(4)

    out_json = base / 'metrics_submissions_actualvalues.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    # Sort results by RMSE (lowest = best)
    results_sorted = sorted(results, key=lambda x: x['rmse_all'] if x['rmse_all'] is not None else float('inf'))

    # Plot RMSEs
    labels = [r['file'] for r in results_sorted]
    rmse_all = [r['rmse_all'] if r['rmse_all'] is not None else np.nan for r in results_sorted]

    x = np.arange(len(labels))
    width = 0.6

    fig, ax = plt.subplots(figsize=(max(10, len(labels)*0.5), 6))
    
    # Color bars: best (lowest RMSE) in green, worst in red, gradient in between
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(rmse_all)))
    bars_all = ax.bar(x, rmse_all, width, label='RMSE', color=colors, edgecolor='black', linewidth=0.5)
    
    # Highlight the best model
    if len(bars_all) > 0:
        bars_all[0].set_edgecolor('darkgreen')
        bars_all[0].set_linewidth(2.5)

    ax.set_xlabel('Submission file', fontsize=11)
    ax.set_ylabel('RMSE (Lower is Better)', fontsize=11)
    ax.set_title('RMSE for Submission Files vs ActualValues (20% Holdout)\nSorted by Performance (Best to Worst)', 
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    out_png = base / 'rmse_actualvalues.png'
    
    # annotate bars with their numeric values (3 decimal places)
    def annotate(bars):
        for bar in bars:
            h = bar.get_height()
            if np.isnan(h):
                continue
            ax.annotate(f'{h:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4),
                        textcoords='offset points',
                        ha='center', va='bottom', fontsize=8, rotation=0)

    annotate(bars_all)

    fig.savefig(out_png, dpi=250)
    print('Saved metrics to', out_json)
    print('Saved plot to', out_png)


if __name__ == '__main__':
    main()
