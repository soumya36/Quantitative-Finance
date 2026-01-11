"""
Comprehensive Diagnostic - Tests entire pipeline step by step
"""
import pandas as pd
import numpy as np
import os
import sys
import traceback
from datetime import datetime

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Create log file
log = open('comprehensive_diagnostic.txt', 'w')

def log_print(msg):
    """Print and log message"""
    print(msg)
    log.write(msg + '\n')
    log.flush()

log_print("="*80)
log_print("COMPREHENSIVE DIAGNOSTIC")
log_print("="*80)

# Test 1: Import modules
log_print("\n[TEST 1] Testing module imports...")
try:
    from Mohapatra_SoumyaRanjan_module1 import DataLoader, DataPreprocessor, FeatureEngineer, CustomCSVData
    log_print("  ✓ Module 1 imported successfully")
except Exception as e:
    log_print(f"  ✗ Module 1 FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

try:
    from Mohapatra_SoumyaRanjan_module2 import DataSplitter, ModelPipeline
    log_print("  ✓ Module 2 imported successfully")
except Exception as e:
    log_print(f"  ✗ Module 2 FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

try:
    from Mohapatra_SoumyaRanjan_module3 import BacktestRunner, ReportGenerator
    log_print("  ✓ Module 3 imported successfully")
except Exception as e:
    log_print(f"  ✗ Module 3 FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

# Test 2: Load tickers
log_print("\n[TEST 2] Testing ticker loading from CSV...")
try:
    loader = DataLoader()
    tickers = loader.load_tickers_from_csv('tickers.csv')
    if tickers:
        log_print(f"  ✓ Loaded {len(tickers)} tickers: {tickers}")
    else:
        log_print("  ✗ No tickers loaded - CSV might be missing")
        sys.exit(1)
except Exception as e:
    log_print(f"  ✗ Ticker loading FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

# Test 3: Download data for first ticker
test_ticker = tickers[0]
log_print(f"\n[TEST 3] Testing data download for {test_ticker}...")
try:
    loader = DataLoader(start_date='2000-01-01', end_date='2021-11-12')
    df = loader.download_stock_data(test_ticker)

    if df.empty:
        log_print(f"  ✗ Downloaded data is EMPTY for {test_ticker}")
        # Try next ticker
        if len(tickers) > 1:
            test_ticker = tickers[1]
            log_print(f"  Trying next ticker: {test_ticker}...")
            df = loader.download_stock_data(test_ticker)

    if not df.empty:
        log_print(f"  ✓ Downloaded {len(df)} rows for {test_ticker}")
        log_print(f"    Columns: {df.columns.tolist()}")
        log_print(f"    Date range: {df['Date'].min()} to {df['Date'].max()}")
        log_print(f"    Sample data:\n{df.head(3)}")
    else:
        log_print(f"  ✗ Could not download data for any ticker")
        sys.exit(1)

except Exception as e:
    log_print(f"  ✗ Data download FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

# Test 4: Data preprocessing
log_print(f"\n[TEST 4] Testing data preprocessing...")
try:
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.preprocess_pipeline(df, normalize=False, fit_scaler=True)
    log_print(f"  ✓ Preprocessed data: {len(df_clean)} rows")
    log_print(f"    Columns after preprocessing: {df_clean.columns.tolist()}")
    log_print(f"    Any NaN values: {df_clean.isna().sum().sum()}")
except Exception as e:
    log_print(f"  ✗ Data preprocessing FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

# Test 5: Feature engineering
log_print(f"\n[TEST 5] Testing feature engineering...")
try:
    feature_engineer = FeatureEngineer()
    df_features = feature_engineer.create_all_features(df_clean)
    log_print(f"  ✓ Created features: {len(df_features)} rows")
    log_print(f"    Total columns: {len(df_features.columns)}")
    log_print(f"    Feature columns: {[col for col in df_features.columns if col not in ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']][:10]}")
    log_print(f"    Target column exists: {'Target' in df_features.columns}")
    log_print(f"    Any NaN values: {df_features.isna().sum().sum()}")
except Exception as e:
    log_print(f"  ✗ Feature engineering FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

# Test 6: Data splitting
log_print(f"\n[TEST 6] Testing data splitting...")
try:
    splitter = DataSplitter(train_ratio=0.6)
    X_train, X_test, y_train, y_test, train_df, test_df = splitter.split_data(
        df_features, target_column='Target', date_column='Date'
    )
    log_print(f"  ✓ Data split successfully")
    log_print(f"    Training samples: {len(X_train)}")
    log_print(f"    Testing samples: {len(X_test)}")
    log_print(f"    Number of features: {X_train.shape[1]}")
    log_print(f"    Target distribution (train): {np.bincount(y_train)}")
    log_print(f"    Target distribution (test): {np.bincount(y_test)}")
except Exception as e:
    log_print(f"  ✗ Data splitting FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

# Test 7: Model training
log_print(f"\n[TEST 7] Testing model training (Random Forest)...")
try:
    pipeline = ModelPipeline(model_type='random_forest', random_state=42)
    model_results = pipeline.run_pipeline(
        X_train, X_test, y_train, y_test,
        tune_hyperparameters=False,  # Skip tuning for speed
        param_grid=None
    )
    log_print(f"  ✓ Model trained successfully")
    log_print(f"    Test Accuracy: {model_results['test_metrics']['accuracy']:.4f}")
    log_print(f"    Test Precision: {model_results['test_metrics']['precision']:.4f}")
    log_print(f"    Test Recall: {model_results['test_metrics']['recall']:.4f}")
    log_print(f"    Test F1: {model_results['test_metrics']['f1_score']:.4f}")
except Exception as e:
    log_print(f"  ✗ Model training FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

# Test 8: Save data for backtesting
log_print(f"\n[TEST 8] Testing data save for backtesting...")
try:
    os.makedirs('stock_data', exist_ok=True)
    csv_path = f'stock_data/{test_ticker.lower()}.csv'
    df.to_csv(csv_path, index=False)
    log_print(f"  ✓ Saved data to {csv_path}")
    log_print(f"    File size: {os.path.getsize(csv_path)} bytes")
except Exception as e:
    log_print(f"  ✗ Data save FAILED: {e}")
    log_print(traceback.format_exc())
    sys.exit(1)

# Test 9: Backtesting
log_print(f"\n[TEST 9] Testing backtesting...")
try:
    # Create BackTrader data feed
    data_feed = CustomCSVData(
        dataname=csv_path,
        datetime=0,
        open=1,
        high=2,
        low=3,
        close=4,
        volume=5,
        openinterest=-1,
        dtformat='%Y-%m-%d'
    )

    # Get feature columns
    feature_columns = splitter.get_feature_columns(df_features)

    # Initialize backtest runner
    runner = BacktestRunner(initial_cash=100000.0, commission=0.001)

    # Run backtest
    backtest_results = runner.run_backtest(
        data_feed=data_feed,
        model=model_results['model'],
        features=feature_columns,
        feature_df=df_features
    )

    if backtest_results:
        log_print(f"  ✓ Backtesting completed")
        log_print(f"    Final Portfolio Value: ${backtest_results.get('final_value', 0):,.2f}")
        log_print(f"    Total Return: {backtest_results.get('return_pct', 0):.2f}%")
        log_print(f"    Sharpe Ratio: {backtest_results.get('sharpe_ratio', 0):.4f}")
        log_print(f"    Max Drawdown: {backtest_results.get('max_drawdown', 0):.2f}%")
        log_print(f"    Total Trades: {backtest_results.get('total_trades', 0)}")
    else:
        log_print(f"  ✗ Backtesting returned no results")

except Exception as e:
    log_print(f"  ✗ Backtesting FAILED: {e}")
    log_print(traceback.format_exc())
    # Don't exit - backtesting might not be critical

log_print("\n" + "="*80)
log_print("DIAGNOSTIC COMPLETE")
log_print("="*80)
log_print("\nCheck 'comprehensive_diagnostic.txt' for full results")

log.close()
print("\n✓ Diagnostic complete! Check 'comprehensive_diagnostic.txt' for details")