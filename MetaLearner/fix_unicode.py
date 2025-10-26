"""
Fix Unicode encoding issues in meta-learner scripts
Replaces Unicode characters with ASCII equivalents
"""
from pathlib import Path
import re

META_ROOT = Path(__file__).parent

# Files to fix
files_to_fix = [
    META_ROOT / "LinearRegression" / "train.py",
    META_ROOT / "RidgeRegression" / "train.py",
    META_ROOT / "LassoRegression" / "train.py",
    META_ROOT / "XGBoost" / "train.py",
    META_ROOT / "GradientBoosting" / "train.py",
]

# Unicode replacements
replacements = {
    '✓': '[OK]',
    '⚠': '[WARNING]',
    '✗': '[X]',
    '❌': '[FAILED]',
    '🎯': '->',
    '📄': '',
    '='*60: '='*60,  # Keep this
}

def fix_file(filepath):
    """Fix Unicode characters in a file"""
    print(f"Fixing: {filepath.name}")
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Replace Unicode characters
        for unicode_char, ascii_char in replacements.items():
            content = content.replace(unicode_char, ascii_char)
        
        # Write back
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"  [OK] Fixed {filepath.name}")
        return True
        
    except Exception as e:
        print(f"  [ERROR] {e}")
        return False

def main():
    print("="*60)
    print("Fixing Unicode Encoding Issues")
    print("="*60)
    
    fixed = 0
    for filepath in files_to_fix:
        if filepath.exists():
            if fix_file(filepath):
                fixed += 1
        else:
            print(f"[WARNING] File not found: {filepath.name}")
    
    print(f"\n{fixed}/{len(files_to_fix)} files fixed successfully!")
    print("\nYou can now run: python run_all_meta_learners.py")

if __name__ == "__main__":
    main()
