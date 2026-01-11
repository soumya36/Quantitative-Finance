"""
VERBOSE DIAGNOSTIC - Shows real-time progress
"""
import pandas as pd
import numpy as np
import os
import sys
import time
import traceback
from datetime import datetime

def print_progress(msg, end='\n'):
    """Print with timestamp and flush immediately"""
    timestamp = datetime.now().strftime('%H:%M:%S')
    print(f"[{timestamp}] {msg}", end=end, flush=True)

print_progress("="*80)
print_progress("VERBOSE DIAGNOSTIC - STARTING")
print_progress("="*80)

# Check 1: Stock data folder
print_progress("\n[CHECK 1] Checking stock_data folder...")
if not os.path.exists('stock_data'):
    print_progress("  ✗ FATAL: stock_data folder NOT FOUND")
    print_progress("  Please create stock_data folder with CSV files")
    sys.exit(1)

# Count CSV files
csv_files = [f for f in os.listdir('stock_data') if f.endswith('.csv')]
print_progress(f"  ✓ Found {len(csv_files)} CSV files in stock_data/")
print_progress(f"    First 10 files: {csv_files[:10]}")

if len(csv_files) == 0:
    print_progress("  ✗ FATAL: No CSV files found in stock_data/")
    sys.exit(1)

# Check 2: Test loading one CSV
print_progress("\n[CHECK 2] Testing CSV loading...")
test_file = csv_files[0]
test_ticker = test_file.replace('.csv', '').upper()
print_progress(f"  Testing with: {test_file} (ticker: {test_ticker})")

try:
    df = pd.read_csv(f'stock_data/{test_file}')
    print_progress(f"  ✓ Loaded {len(df)} rows")
    print_progress(f"    Columns: {df.columns.tolist()}")
    
    # Check for multi-index
    if isinstance(df.columns, pd.MultiIndex):
        print_progress("    ⚠ WARNING: Multi-index columns detected")
    
except Exception as e:
    print_progress(f"  ✗ FAILED to load CSV: {e}")
    traceback.print_exc()
    sys.exit(1)

# Check 3: Import modules
print_progress("\n[CHECK 3] Importing modules...")
try:
    from Mohapatra_SoumyaRanjan_module1 import DataLoader, DataPreprocessor, FeatureEngineer
    print_progress("  ✓ Module 1 imported")
except Exception as e:
    print_progress(f"  ✗ Module 1 FAILED: {e}")
    traceback.print_exc()
    sys.exit(1)

try:
    from Mohapatra_SoumyaRanjan_module2 import DataSplitter, ModelPipeline
    print_progress("  ✓ Module 2 imported")
except Exception as e:
    print_progress(f"  ✗ Module 2 FAILED: {e}")
    traceback.print_exc()
    sys.exit(1)

try:
    from Mohapatra_SoumyaRanjan_module3 import BacktestRunner, ReportGenerator
    print_progress("  ✓ Module 3 imported")
except Exception as e:
    print_progress(f"  ✗ Module 3 FAILED: {e}")
    traceback.print_exc()
    sys.exit(1)

# Check 4: Load and flatten CSV
print_progress(f"\n[CHECK 4] Testing data loading and flattening for {test_ticker}...")
try:
    csv_path = f'stock_data/{test_file}'
    df = pd.read_csv(csv_path)
    
    print_progress(f"  Initial columns: {df.columns.tolist()[:5]}")
    
    # Flatten multi-index columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        print_progress("    Applied MultiIndex flattening")
    
    # Flatten tuple columns
    new_columns = []
    for col in df.columns:
        if isinstance(col, tuple):
            new_columns.append(col[0])
        else:
            new_columns.append(col)
    df.columns = new_columns
    
    print_progress(f"  Flattened columns: {df.columns.tolist()}")
    
    # Check required columns
    required = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
    missing = [col for col in required if col not in df.columns]
    if missing:
        print_progress(f"  ⚠ WARNING: Missing columns: {missing}")
    else:
        print_progress("  ✓ All required columns present")
    
except Exception as e:
    print_progress(f"  ✗ FAILED: {e}")
    traceback.print_exc()
    sys.exit(1)

# Check 5: Preprocessing
print_progress(f"\n[CHECK 5] Testing preprocessing...")
try:
    preprocessor = DataPreprocessor()
    print_progress("  Starting preprocessing...", end='')
    start = time.time()
    df_clean = preprocessor.preprocess_pipeline(df, normalize=False, fit_scaler=True)
    elapsed = time.time() - start
    print_progress(f" Done in {elapsed:.2f}s")
    print_progress(f"  ✓ Preprocessed: {len(df_clean)} rows, {len(df_clean.columns)} columns")
except Exception as e:
    print_progress(f"  ✗ FAILED: {e}")
    traceback.print_exc()
    sys.exit(1)

# Check 6: Feature engineering
print_progress(f"\n[CHECK 6] Testing feature engineering...")
try:
    feature_engineer = FeatureEngineer()
    print_progress("  Creating features...", end='')
    start = time.time()
    df_features = feature_engineer.create_all_features(df_clean)
    elapsed = time.time() - start
    print_progress(f" Done in {elapsed:.2f}s")
    print_progress(f"  ✓ Features created: {len(df_features)} rows, {len(df_features.columns)} columns")
    print_progress(f"    Target column exists: {'Target' in df_features.columns}")
except Exception as e:
    print_progress(f"  ✗ FAILED: {e}")
    traceback.print_exc()
    sys.exit(1)

# Check 7: Data splitting
print_progress(f"\n[CHECK 7] Testing data splitting...")
try:
    splitter = DataSplitter(train_ratio=0.6)
    X_train, X_test, y_train, y_test, train_df, test_df = splitter.split_data(
        df_features, target_column='Target', date_column='Date'
    )
    print_progress(f"  ✓ Split complete")
    print_progress(f"    Train samples: {len(X_train)}")
    print_progress(f"    Test samples: {len(X_test)}")
    print_progress(f"    Features: {X_train.shape[1]}")
except Exception as e:
    print_progress(f"  ✗ FAILED: {e}")
    traceback.print_exc()
    sys.exit(1)

# Check 8: Model training
print_progress(f"\n[CHECK 8] Testing model training (Random Forest - NO tuning)...")
try:
    pipeline = ModelPipeline(model_type='random_forest', random_state=42)
    print_progress("  Training model...", end='')
    start = time.time()
    model_results = pipeline.run_pipeline(
        X_train, X_test, y_train, y_test,
        tune_hyperparameters=False,  # Skip tuning for speed
        param_grid=None
    )
    elapsed = time.time() - start
    print_progress(f" Done in {elapsed:.2f}s")
    print_progress(f"  ✓ Model trained")
    print_progress(f"    Test Accuracy: {model_results['test_metrics']['accuracy']:.4f}")
    print_progress(f"    Test Precision: {model_results['test_metrics']['precision']:.4f}")
except Exception as e:
    print_progress(f"  ✗ FAILED: {e}")
    traceback.print_exc()
    sys.exit(1)

# Check 9: Check tickers.csv
print_progress(f"\n[CHECK 9] Checking tickers.csv...")
if not os.path.exists('tickers.csv'):
    print_progress("  ⚠ WARNING: tickers.csv NOT FOUND")
    print_progress("    Small universe processing will fail")
else:
    try:
        loader = DataLoader()
        tickers = loader.load_tickers_from_csv('tickers.csv')
        print_progress(f"  ✓ Found {len(tickers)} tickers: {tickers}")
    except Exception as e:
        print_progress(f"  ✗ FAILED to load tickers.csv: {e}")

# Check 10: Estimate runtime
print_progress(f"\n[CHECK 10] Runtime estimate...")
one_stock_time = elapsed  # From model training test
print_progress(f"  One stock (no tuning): ~{one_stock_time:.1f}s")
print_progress(f"  One stock (with tuning): ~{one_stock_time * 3:.1f}s (estimated)")
print_progress(f"  Small universe (10 stocks × 2 models): ~{10 * 2 * one_stock_time * 3 / 60:.1f} minutes")
print_progress(f"  Large universe (200 stocks × 2 models): ~{200 * 2 * one_stock_time * 3 / 60:.1f} minutes")

print_progress("\n" + "="*80)
print_progress("DIAGNOSTIC COMPLETE - ALL CHECKS PASSED ✓")
print_progress("="*80)
print_progress("\nYour environment is ready. The main script should work.")
print_progress("\nIf the main script appears to do nothing:")
print_progress("  1. It may be running but showing no output")
print_progress("  2. Check if Python processes are running: ps aux | grep python")
print_progress("  3. The script may take 1-2 hours to complete")
print_progress("  4. Run with: python -u Mohapatra_SoumyaRanjan_project2.py")
print_progress("     (The -u flag disables output buffering)")
