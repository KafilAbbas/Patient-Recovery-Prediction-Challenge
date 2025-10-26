import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def main():
    base = Path(__file__).parent
    corr_path = base / 'correlations.csv'
    
    if not corr_path.exists():
        print(f'Correlation file not found at {corr_path}')
        return
    
    # Read correlation matrix
    corr_df = pd.read_csv(corr_path, index_col=0)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(corr_df, 
                annot=False,          # Don't show correlation values
                cmap='coolwarm',      # Color scheme (blue=negative, red=positive)
                center=0,             # Center colormap at 0
                square=True,          # Make cells square
                linewidths=1,         # Add lines between cells
                linecolor='white',    # White lines
                cbar_kws={'label': 'Correlation Coefficient', 'shrink': 0.8},
                vmin=-1, vmax=1,      # Set scale from -1 to 1
                ax=ax)
    
    # Customize labels
    ax.set_title('Feature Correlation Matrix Heatmap', 
                 fontsize=16, fontweight='bold', pad=20)
    
    # Rotate labels for better readability
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figure
    out_png = base / 'correlation_heatmap.png'
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    print(f'Saved correlation heatmap to {out_png}')
    
    # Print strongest correlations (excluding diagonal)
    print('\n=== Strongest Correlations ===')
    
    # Get upper triangle to avoid duplicates
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    corr_values = corr_df.where(mask)
    
    # Flatten and sort
    corr_list = []
    for i in range(len(corr_df.columns)):
        for j in range(i+1, len(corr_df.columns)):
            corr_list.append({
                'Feature 1': corr_df.columns[i],
                'Feature 2': corr_df.columns[j],
                'Correlation': corr_df.iloc[i, j]
            })
    
    corr_sorted = sorted(corr_list, key=lambda x: abs(x['Correlation']), reverse=True)
    
    print('\nTop 10 Strongest Correlations:')
    for idx, item in enumerate(corr_sorted[:10], 1):
        print(f"{idx}. {item['Feature 1']} <-> {item['Feature 2']}: {item['Correlation']:.4f}")


if __name__ == '__main__':
    main()
