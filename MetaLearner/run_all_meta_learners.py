"""
Run All Meta-Learners and Compare Results
==========================================
This script trains all 6 meta-learners sequentially and compares their performance
"""
import subprocess
import json
import pandas as pd
from pathlib import Path
import time
from datetime import datetime

# Configuration
META_ROOT = Path(__file__).parent
RESULTS_FILE = META_ROOT / "meta_learner_comparison.json"
RESULTS_CSV = META_ROOT / "meta_learner_comparison.csv"

# Meta-learners to run
META_LEARNERS = [
    {
        'name': 'LinearRegression',
        'path': META_ROOT / 'LinearRegression' / 'train.py',
        'description': 'Linear with feature selection + scaling'
    },
    {
        'name': 'RidgeRegression',
        'path': META_ROOT / 'RidgeRegression' / 'train.py',
        'description': 'L2 regularization (recommended for stacking)'
    },
    {
        'name': 'LassoRegression',
        'path': META_ROOT / 'LassoRegression' / 'train.py',
        'description': 'L1 regularization + automatic feature selection'
    },
    {
        'name': 'XGBoost',
        'path': META_ROOT / 'XGBoost' / 'train.py',
        'description': 'Gradient boosting with 7 hyperparameters'
    },
    {
        'name': 'RandomForest',
        'path': META_ROOT / 'RandomForest' / 'train.py',
        'description': 'Ensemble of decision trees'
    },
    {
        'name': 'GradientBoosting',
        'path': META_ROOT / 'GradientBoosting' / 'train.py',
        'description': 'Sequential boosting of trees'
    }
]


def run_meta_learner(learner_info):
    """Run a single meta-learner and collect results"""
    print("\n" + "="*80)
    print(f"Training: {learner_info['name']}")
    print(f"Description: {learner_info['description']}")
    print("="*80)
    
    start_time = time.time()
    
    try:
        # Run the training script
        result = subprocess.run(
            ['python', str(learner_info['path'])],
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout
        )
        
        elapsed_time = time.time() - start_time
        
        if result.returncode != 0:
            print(f"❌ Error running {learner_info['name']}")
            print(f"Error output:\n{result.stderr}")
            return {
                'name': learner_info['name'],
                'status': 'failed',
                'error': result.stderr,
                'time': elapsed_time
            }
        
        # Parse the results
        report_path = META_ROOT / learner_info['name'] / f"{learner_info['name']}_outputs" / "cv_report.json"
        
        if not report_path.exists():
            print(f"⚠️  Report file not found: {report_path}")
            return {
                'name': learner_info['name'],
                'status': 'no_report',
                'time': elapsed_time
            }
        
        with open(report_path, 'r') as f:
            report = json.load(f)
        
        print(f"\n✅ {learner_info['name']} completed successfully!")
        print(f"   RMSE: {report['rmse']:.6f}")
        print(f"   Trials: {report.get('total_trials', 'N/A')}")
        print(f"   Time: {elapsed_time:.1f}s")
        
        # Extract weight information
        weights = {}
        if 'weights' in report:
            for w in report['weights']:
                weights[w['model']] = w['weight']
        
        return {
            'name': learner_info['name'],
            'status': 'success',
            'rmse': report['rmse'],
            'best_params': report.get('best_params', {}),
            'total_trials': report.get('total_trials', 0),
            'base_models_count': report.get('base_models_count', 0),
            'weights': weights,
            'intercept': report.get('intercept', None),
            'selected_features': report.get('selected_features', None),
            'time': elapsed_time
        }
        
    except subprocess.TimeoutExpired:
        elapsed_time = time.time() - start_time
        print(f"⏱️  Timeout after {elapsed_time:.1f}s")
        return {
            'name': learner_info['name'],
            'status': 'timeout',
            'time': elapsed_time
        }
    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"❌ Exception: {str(e)}")
        return {
            'name': learner_info['name'],
            'status': 'exception',
            'error': str(e),
            'time': elapsed_time
        }


def display_comparison(results):
    """Display comparison table of all results"""
    print("\n" + "="*80)
    print("META-LEARNER COMPARISON RESULTS")
    print("="*80)
    
    # Sort by RMSE (lower is better)
    successful = [r for r in results if r['status'] == 'success']
    successful.sort(key=lambda x: x['rmse'])
    
    if not successful:
        print("❌ No successful runs to compare")
        return
    
    print(f"\n{'Rank':<6} {'Model':<25} {'RMSE':<12} {'Trials':<8} {'Time':<10}")
    print("-" * 80)
    
    for idx, result in enumerate(successful, 1):
        rank_symbol = "🏆" if idx == 1 else "🥈" if idx == 2 else "🥉" if idx == 3 else f"{idx}."
        print(f"{rank_symbol:<6} {result['name']:<25} {result['rmse']:<12.6f} {result['total_trials']:<8} {result['time']:<10.1f}s")
    
    # Best model details
    best = successful[0]
    print("\n" + "="*80)
    print(f"🏆 BEST MODEL: {best['name']}")
    print("="*80)
    print(f"RMSE: {best['rmse']:.6f}")
    print(f"Total Trials: {best['total_trials']}")
    print(f"Training Time: {best['time']:.1f}s")
    print(f"\nBest Parameters:")
    for key, value in best['best_params'].items():
        print(f"  {key}: {value}")
    
    if best.get('weights'):
        print(f"\nLearned Weights (Top 5):")
        sorted_weights = sorted(best['weights'].items(), key=lambda x: abs(x[1]), reverse=True)[:5]
        for model, weight in sorted_weights:
            print(f"  {model:20s}: {weight:+.6f}")
        
        if best.get('intercept') is not None:
            print(f"  {'Intercept':20s}: {best['intercept']:+.6f}")
    
    # Failed runs
    failed = [r for r in results if r['status'] != 'success']
    if failed:
        print("\n" + "="*80)
        print("⚠️  FAILED/INCOMPLETE RUNS")
        print("="*80)
        for result in failed:
            print(f"  {result['name']}: {result['status']}")
            if 'error' in result:
                print(f"    Error: {result['error'][:100]}...")


def save_results(results):
    """Save results to JSON and CSV"""
    # Save JSON
    output = {
        'timestamp': datetime.now().isoformat(),
        'total_runs': len(results),
        'successful': sum(1 for r in results if r['status'] == 'success'),
        'failed': sum(1 for r in results if r['status'] != 'success'),
        'results': results
    }
    
    with open(RESULTS_FILE, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n✅ Results saved to: {RESULTS_FILE}")
    
    # Save CSV for easy viewing
    successful = [r for r in results if r['status'] == 'success']
    if successful:
        df_data = []
        for r in successful:
            row = {
                'Model': r['name'],
                'RMSE': r['rmse'],
                'Trials': r['total_trials'],
                'Time(s)': round(r['time'], 1),
                'Status': r['status']
            }
            # Add parameter info
            for key, value in r['best_params'].items():
                row[f'param_{key}'] = value
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        df = df.sort_values('RMSE')
        df.to_csv(RESULTS_CSV, index=False)
        print(f"✅ CSV saved to: {RESULTS_CSV}")


def main():
    """Main execution"""
    print("="*80)
    print("META-LEARNER TRAINING PIPELINE")
    print("="*80)
    print(f"Training {len(META_LEARNERS)} meta-learners...")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    total_start = time.time()
    results = []
    
    # Run each meta-learner
    for learner in META_LEARNERS:
        result = run_meta_learner(learner)
        results.append(result)
    
    total_time = time.time() - total_start
    
    # Display comparison
    display_comparison(results)
    
    # Save results
    save_results(results)
    
    print("\n" + "="*80)
    print(f"Total execution time: {total_time/60:.1f} minutes")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # Print recommendation
    successful = [r for r in results if r['status'] == 'success']
    if successful:
        best = min(successful, key=lambda x: x['rmse'])
        print(f"\n🎯 RECOMMENDATION: Use {best['name']} for final submission")
        submission_path = META_ROOT.parent / "SubmissionFiles" / f"Meta_{best['name']}_submission.csv"
        if submission_path.exists():
            print(f"📄 Submission file: {submission_path}")


if __name__ == "__main__":
    main()
