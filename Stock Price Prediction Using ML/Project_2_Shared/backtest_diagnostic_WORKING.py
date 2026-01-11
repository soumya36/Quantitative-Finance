"""
BACKTEST DIAGNOSTIC - Reveals Why Backtests Are Failing
"""

import pandas as pd
import sys
import os
import traceback

print("=" * 80)
print("BACKTEST DIAGNOSTIC - IDENTIFYING THE PROBLEM")
print("=" * 80)

# Step 1: Import modules
try:
    from Mohapatra_SoumyaRanjan_module1 import (
        FeatureEngineer, DataPreprocessor, CustomCSVData
    )
    from Mohapatra_SoumyaRanjan_module2 import ModelPipeline, DataSplitter
    from Mohapatra_SoumyaRanjan_module3 import BacktestRunner
    print("✓ All modules imported successfully")
except Exception as e:
    print(f"✗ Module import failed: {e}")
    traceback.print_exc()
    sys.exit(1)

# Step 2: Load test data
print("\n" + "=" * 80)
print("STEP 1: LOADING TEST DATA (FIX)")
print("=" * 80)

ticker = 'FIX'
csv_file = 'stock_data/fix.csv'

if not os.path.exists(csv_file):
    print(f"✗ CSV file not found: {csv_file}")
    sys.exit(1)

df = pd.read_csv(csv_file)
print(f"✓ Loaded CSV: {len(df)} rows")
print(f"  Columns: {list(df.columns)}")
print(f"  Date range: {df['Date'].min()} to {df['Date'].max()}")

# Step 3: Prepare features
print("\n" + "=" * 80)
print("STEP 2: CREATING FEATURES")
print("=" * 80)

try:
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.preprocess_pipeline(df, normalize=False, fit_scaler=True)
    print(f"✓ Data preprocessed: {len(df_clean)} rows")
    
    feature_engineer = FeatureEngineer()
    df_features = feature_engineer.create_all_features(df_clean)
    print(f"✓ Features created: {len(df_features)} rows, {len(df_features.columns)} columns")
    print(f"  Feature date range: {df_features['Date'].min()} to {df_features['Date'].max()}")
    print(f"  Has 'Date' column: {'Date' in df_features.columns}")
    print(f"  Index type: {type(df_features.index)}")
    
except Exception as e:
    print(f"✗ Feature creation failed: {e}")
    traceback.print_exc()
    sys.exit(1)

# Step 4: Train model
print("\n" + "=" * 80)
print("STEP 3: TRAINING MODEL")
print("=" * 80)

try:
    splitter = DataSplitter(train_ratio=0.6)
    X_train, X_test, y_train, y_test, train_df, test_df = splitter.split_data(
        df_features, target_column='Target', date_column='Date'
    )
    
    feature_columns = splitter.get_feature_columns(df_features)
    print(f"✓ Data split: {len(X_train)} train, {len(X_test)} test")
    print(f"  Feature columns: {len(feature_columns)} features")
    
    pipeline = ModelPipeline(model_type='random_forest', random_state=42)
    model_results = pipeline.run_pipeline(
        X_train, X_test, y_train, y_test,
        tune_hyperparameters=False
    )
    
    model = model_results['model']
    print(f"✓ Model trained successfully")
    print(f"  Accuracy: {model_results['test_metrics']['accuracy']:.4f}")
    
except Exception as e:
    print(f"✗ Model training failed: {e}")
    traceback.print_exc()
    sys.exit(1)

# Step 5: Attempt backtest (THIS IS WHERE IT FAILS)
print("\n" + "=" * 80)
print("STEP 4: RUNNING BACKTEST - THIS IS WHERE IT FAILS")
print("=" * 80)

print("\nAttempting backtest with CURRENT project2.py method...")
print("  Parameters being passed:")
print(f"    data_feed=CustomCSVData(...)")
print(f"    model={type(model).__name__}")
print(f"    features={len(feature_columns)} feature names")
print(f"    feature_df.shape={df_features.shape}")

try:
    # This is how project2.py CURRENTLY calls it (WRONG!)
    data_feed = CustomCSVData(
        dataname=csv_file, datetime=0, open=1, high=2, low=3,
        close=4, volume=5, openinterest=-1, dtformat='%Y-%m-%d'
    )
    
    runner = BacktestRunner(initial_cash=100000.0, commission=0.001)
    
    print("\nCalling runner.run_backtest() with project2.py parameters...")
    backtest_results = runner.run_backtest(
        data_feed=data_feed,  # WRONG! Module3 expects 'csv_file'
        model=model,
        features=feature_columns,  # WRONG! Module3 expects 'feature_names'
        feature_df=df_features
    )
    
    if backtest_results:
        print(f"✓ Backtest succeeded (unexpected!)")
        print(f"  Total trades: {backtest_results.get('total_trades', 0)}")
    else:
        print(f"✗ Backtest returned None (EXPECTED - this is the bug!)")
        
except Exception as e:
    print(f"\n✗ EXCEPTION CAUGHT! This is why backtests fail:")
    print(f"  Error type: {type(e).__name__}")
    print(f"  Error message: {str(e)}")
    print("\n  Full traceback:")
    traceback.print_exc()

# Step 6: Try CORRECT method
print("\n" + "=" * 80)
print("STEP 5: TESTING CORRECT METHOD")
print("=" * 80)

print("\nAttempting backtest with CORRECT module3 parameters...")
print("  Parameters module3 actually expects:")
print(f"    csv_file='{csv_file}'")
print(f"    ticker='{ticker}'")
print(f"    model={type(model).__name__}")
print(f"    feature_names={len(feature_columns)} feature names")
print(f"    feature_df.shape={df_features.shape}")

try:
    runner2 = BacktestRunner(initial_cash=100000.0, commission=0.001)
    
    print("\nCalling runner.run_backtest() with CORRECT parameters...")
    backtest_results = runner2.run_backtest(
        csv_file=csv_file,  # CORRECT!
        ticker=ticker,  # CORRECT!
        model=model,
        feature_names=feature_columns,  # CORRECT!
        feature_df=df_features
    )
    
    if backtest_results:
        print(f"\n✓✓✓ BACKTEST SUCCEEDED! ✓✓✓")
        print(f"\n  Results:")
        print(f"    Total trades: {backtest_results.get('total_trades', 0)}")
        print(f"    Sharpe ratio: {backtest_results.get('sharpe_ratio', 'N/A')}")
        print(f"    Max drawdown: {backtest_results.get('max_drawdown', 0):.2f}%")
        print(f"    Total return: {backtest_results.get('return_pct', 0):.2f}%")
        print(f"    Win ratio: {backtest_results.get('win_ratio', 0):.2f}%")
    else:
        print(f"\n✗ Backtest still returned None")
        print("  There may be another issue...")
        
except Exception as e:
    print(f"\n✗ EXCEPTION with correct parameters:")
    print(f"  Error type: {type(e).__name__}")
    print(f"  Error message: {str(e)}")
    print("\n  Full traceback:")
    traceback.print_exc()

print("\n" + "=" * 80)
print("DIAGNOSTIC COMPLETE")
print("=" * 80)
print("\nSUMMARY:")
print("  The problem is a PARAMETER MISMATCH between project2.py and module3.py")
print("  ")
print("  project2.py calls:    run_backtest(data_feed=..., features=...)")
print("  module3.py expects:   run_backtest(csv_file=..., ticker=..., feature_names=...)")
print("  ")
print("  The silent 'except Exception: return None' in module3 hides the error!")
print("=" * 80)
