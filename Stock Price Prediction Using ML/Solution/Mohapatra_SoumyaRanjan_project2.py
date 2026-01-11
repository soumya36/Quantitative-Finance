"""
Main Project File WITH PROGRESS INDICATORS
Shows real-time progress so you know it's working
"""

import pandas as pd
import numpy as np
import os
import sys
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

# Import custom modules
from Mohapatra_SoumyaRanjan_module1 import (
    CustomCSVData, DataLoader, DataPreprocessor, FeatureEngineer
)
from Mohapatra_SoumyaRanjan_module2 import (
    MLModelTrainer, HyperparameterTuner, ModelEvaluator,
    DataSplitter, ModelPipeline
)
from Mohapatra_SoumyaRanjan_module3 import (
    MLStrategy, BacktestRunner, ReportGenerator, StrategyAnalyzer
)

# BackTrader import
try:
    import backtrader as bt
except ImportError:
    pass


def log(msg, end='\n'):
    """Print with timestamp and flush immediately"""
    timestamp = datetime.now().strftime('%H:%M:%S')
    print(f"[{timestamp}] {msg}", end=end, flush=True)


class ProjectConfig:
    """Configuration parameters for the project."""
    START_DATE = '2000-01-01'
    END_DATE = '2021-11-12'
    TRAIN_RATIO = 0.6
    RANDOM_STATE = 42
    MODEL_TYPES = ['random_forest', 'svm']
    INITIAL_CASH = 100000.0
    COMMISSION = 0.001
    SMALL_UNIVERSE_TICKERS = 'tickers.csv'
    LARGE_UNIVERSE_TICKERS_NASD = 'tickers_nasd.csv'
    LARGE_UNIVERSE_TICKERS_NYSE = 'tickers_nyse.csv'
    STOCK_DATA_DIR = 'stock_data'
    REPORTS_DIR = 'reports'
    SMALL_UNIVERSE_OUTPUT = 'small_universe_results.csv'
    LARGE_UNIVERSE_OUTPUT = 'large_universe_results.csv'
    ACCURACY_THRESHOLD = 0.5014
    PRECISION_THRESHOLD = 0.5141
    MAX_LARGE_UNIVERSE_STOCKS = 200


def load_data_from_csv(ticker, config):
    """Load existing stock data from CSV file."""
    try:
        csv_path = os.path.join(config.STOCK_DATA_DIR, '{}.csv'.format(ticker.lower()))
        
        if not os.path.exists(csv_path):
            return None, False
        
        df = pd.read_csv(csv_path)
        
        # Flatten multi-index columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        new_columns = []
        for col in df.columns:
            if isinstance(col, tuple):
                new_columns.append(col[0])
            else:
                new_columns.append(col)
        df.columns = new_columns
        
        # DATA VALIDATION: Check for corrupted data
        # Skip files where numeric columns contain very long strings (corrupted data)
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in numeric_cols:
            if col in df.columns:
                # Check if column contains strings
                if df[col].dtype == 'object':
                    # Check if any string is abnormally long (sign of corruption)
                    max_str_len = df[col].astype(str).str.len().max()
                    if max_str_len > 50:  # Normal numbers are < 20 chars
                        # Corrupted data detected
                        return None, False
                    # Try to convert to numeric
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    # If too many NaN after conversion, skip
                    if df[col].isna().sum() / len(df) > 0.5:
                        return None, False
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            # Skip if Date column has too many invalid dates
            if df['Date'].isna().sum() / len(df) > 0.5:
                return None, False
        
        # Remove rows with NaN in critical columns
        df = df.dropna(subset=['Close'])
        
        if df.empty or len(df) < 300:
            return None, False
        
        return df, True
        
    except Exception as e:
        return None, False


def load_and_prepare_data(ticker, config):
    """Load and prepare data for a single ticker."""
    try:
        df, success = load_data_from_csv(ticker, config)
        
        if not success or df is None:
            return None, False

        preprocessor = DataPreprocessor()
        df_clean = preprocessor.preprocess_pipeline(df, normalize=False, fit_scaler=True)
        
        feature_engineer = FeatureEngineer()
        df_features = feature_engineer.create_all_features(df_clean)

        if df_features.empty or len(df_features) < 100:
            return None, False

        return df_features, True

    except Exception as e:
        return None, False


def train_and_evaluate_models(df_features, ticker, config):
    """Train and evaluate both ML models for a ticker."""
    results = {}
    splitter = DataSplitter(train_ratio=config.TRAIN_RATIO)
    X_train, X_test, y_train, y_test, train_df, test_df = splitter.split_data(
        df_features, target_column='Target', date_column='Date'
    )

    for model_type in config.MODEL_TYPES:
        try:
            log(f"      Training {model_type}...", end='')
            pipeline = ModelPipeline(model_type=model_type, random_state=config.RANDOM_STATE)

            # FAST MODE: No hyperparameter tuning (saves 10-15 min per model)
            model_results = pipeline.run_pipeline(
                X_train, X_test, y_train, y_test,
                tune_hyperparameters=False,  # Changed from True to False
                param_grid=None
            )
            log(f" Acc={model_results['test_metrics']['accuracy']:.4f}")

            results[model_type] = {
                'model': model_results['model'],
                'test_metrics': model_results['test_metrics'],
                'train_metrics': model_results['train_metrics'],
                'y_test_pred': model_results['y_test_pred'],
                'y_test_proba': model_results['y_test_proba'],
                'feature_columns': splitter.get_feature_columns(df_features),
                'test_df': test_df,
                'full_df': df_features
            }
        except Exception as e:
            log(f" FAILED")
            results[model_type] = None

    return results


def run_backtest_for_ticker(ticker, model, feature_columns, df_features, config):
    """Run backtest for a ticker with a trained model."""
    try:
        csv_path = os.path.join(config.STOCK_DATA_DIR, '{}.csv'.format(ticker.lower()))
        if not os.path.exists(csv_path):
            return None

        # Load price data into DataFrame and prepare index
        price_df = pd.read_csv(csv_path)
        # Ensure Date column is parsed and set as index if present
        if 'Date' in price_df.columns:
            price_df['Date'] = pd.to_datetime(price_df['Date'], errors='coerce')
            price_df.set_index('Date', inplace=True)
        else:
            # Try to coerce index to datetime if possible
            try:
                price_df.index = pd.to_datetime(price_df.index)
            except Exception:
                pass

        # Ensure feature_df has a proper Date column or datetime index aligned to price_df
        try:
            fd = df_features.copy()
            if 'Date' in fd.columns:
                fd['Date'] = pd.to_datetime(fd['Date'], errors='coerce')
                # Normalize to date-only (no time)
                fd['Date'] = fd['Date'].dt.normalize()
            elif isinstance(fd.index, pd.DatetimeIndex):
                fd = fd.reset_index()
                fd.iloc[:, 0] = pd.to_datetime(fd.iloc[:, 0], errors='coerce').dt.normalize()
                fd.rename(columns={fd.columns[0]: 'Date'}, inplace=True)

            # If Date column still missing or has NaT, try to infer from price_df by intersection
            if 'Date' not in fd.columns or fd['Date'].isna().all():
                # Align by using price_df index as Date and trimming to feature length
                dates = price_df.index.normalize()
                fd = fd.reset_index(drop=True)
                fd['Date'] = dates[:len(fd)]

            # Finally, ensure Date column is present and normalized
            fd['Date'] = pd.to_datetime(fd['Date'], errors='coerce').dt.normalize()
            # Set Date as index so MLStrategy.iterrows() yields Timestamp keys (not integer indices)
            try:
                fd = fd.set_index('Date')
            except Exception:
                pass
            df_features = fd
        except Exception:
            # If anything goes wrong, leave df_features as-is (caller already did validations)
            pass

        runner = BacktestRunner(initial_cash=config.INITIAL_CASH, commission=config.COMMISSION)
        backtest_results = runner.run_backtest(
            ticker=ticker,
            model=model,
            feature_names=feature_columns,
            feature_df=df_features,
            price_data=price_df
        )

        return backtest_results
    except Exception as e:
        return None


def generate_reports(ticker, model_name, backtest_results, ml_metrics, config):
    """Generate HTML reports for a ticker and model."""
    try:
        report_gen = ReportGenerator(output_dir=config.REPORTS_DIR)
        report_path = report_gen.generate_custom_html_report(
            backtest_results=backtest_results, ticker=ticker,
            model_name=model_name, ml_metrics=ml_metrics,
            output_filename='report_{}_{}.html'.format(ticker, model_name)
        )
        return report_path
    except Exception as e:
        return ""


def get_available_tickers_from_folder(stock_data_dir):
    """Get list of tickers from existing CSV files."""
    tickers = []
    if not os.path.exists(stock_data_dir):
        return tickers

    for filename in os.listdir(stock_data_dir):
        if filename.endswith('.csv'):
            ticker = filename.replace('.csv', '').upper()
            tickers.append(ticker)

    return sorted(tickers)


def process_small_universe(config):
    """Process small universe (10 tickers)."""
    log("\n" + "="*80)
    log("STEP 1: PROCESSING SMALL UNIVERSE")
    log("="*80)

    loader = DataLoader()
    tickers = loader.load_tickers_from_csv(config.SMALL_UNIVERSE_TICKERS)

    if not tickers:
        log("  ✗ No tickers found in tickers.csv")
        return pd.DataFrame(), {}

    tickers = tickers[:10]
    log(f"  Processing {len(tickers)} tickers: {tickers}")

    all_results = {}
    summary_data = []

    for i, ticker in enumerate(tickers, 1):
        log(f"\n  [{i}/{len(tickers)}] Processing {ticker}...")

        log(f"    Loading data...", end='')
        df_features, success = load_and_prepare_data(ticker, config)
        if not success or df_features is None:
            log(" FAILED - skipping")
            continue
        log(f" OK ({len(df_features)} rows)")

        model_results = train_and_evaluate_models(df_features, ticker, config)
        all_results[ticker] = model_results

        for model_type in config.MODEL_TYPES:
            if model_results.get(model_type) is None:
                continue

            model_data = model_results[model_type]
            test_metrics = model_data['test_metrics']

            # ============= DATE FIX & DEBUG START =============
            # Get the feature DataFrame
            full_df = model_data['full_df']

            # DEBUG: Check what we have (only for non-FIX stocks)
            if ticker != 'FIX':
                print(f"\n  🔍 DEBUG {ticker} ({model_type}):")
                print(f"      Shape: {full_df.shape}")
                print(f"      Has 'Date' column: {'Date' in full_df.columns}")
                print(f"      Index type: {type(full_df.index).__name__}")
                print(f"      Index name: {full_df.index.name}")

                if 'Date' in full_df.columns:
                    print(f"      ✓ Date column exists")
                    print(f"      Date dtype: {full_df['Date'].dtype}")
                    print(f"      Date sample: {list(full_df['Date'].head(3))}")
                elif isinstance(full_df.index, pd.DatetimeIndex):
                    print(f"      ⚠️  Date is in INDEX, not column!")
                    print(f"      Index sample: {list(full_df.index[:3])}")
                else:
                    print(f"      ❌ NO DATE FOUND!")
                    print(f"      Columns: {list(full_df.columns)[:5]}")

            # Ensure feature DataFrame has proper Date column
            if 'Date' not in full_df.columns:
                if isinstance(full_df.index, pd.DatetimeIndex):
                    full_df = full_df.reset_index()
                    if full_df.columns[0] != 'Date':
                        full_df.rename(columns={full_df.columns[0]: 'Date'}, inplace=True)
                    model_data['full_df'] = full_df
                    if ticker != 'FIX':
                        print(f"      🔧 FIXED: Moved Date from index to column")
                elif full_df.index.name and 'date' in str(full_df.index.name).lower():
                    full_df = full_df.reset_index()
                    model_data['full_df'] = full_df
                    if ticker != 'FIX':
                        print(f"      🔧 FIXED: Reset index to create Date column")
            # ============= DATE FIX & DEBUG END =============

            log(f"      Running backtest...", end='')
            backtest_results = run_backtest_for_ticker(
                ticker=ticker,
                model=model_data['model'],
                feature_columns=model_data['feature_columns'],
                df_features=model_data['full_df'],
                config=config
            )
            if backtest_results:
                log(f" Sharpe={backtest_results.get('sharpe_ratio', 0):.3f}")
            else:
                log(" FAILED")

            summary_row = {
                'Ticker': ticker,
                'Model': model_type,
                'Accuracy': test_metrics.get('accuracy', 0),
                'Precision': test_metrics.get('precision', 0),
                'Recall': test_metrics.get('recall', 0),
                'F1_Score': test_metrics.get('f1_score', 0),
                'ROC_AUC': test_metrics.get('roc_auc', 0) if test_metrics.get('roc_auc') else 0,
            }

            if backtest_results:
                summary_row.update({
                    'Sharpe_Ratio': backtest_results.get('sharpe_ratio', 0) if backtest_results.get('sharpe_ratio') else 0,
                    'Max_Drawdown': backtest_results.get('max_drawdown', 0) if backtest_results.get('max_drawdown') else 0,
                    'Total_Return_%': backtest_results.get('return_pct', 0),
                    'Win_Ratio': backtest_results.get('win_ratio', 0),
                    'Total_Trades': backtest_results.get('total_trades', 0)
                })
            else:
                summary_row.update({
                    'Sharpe_Ratio': 0, 'Max_Drawdown': 0,
                    'Total_Return_%': 0, 'Win_Ratio': 0, 'Total_Trades': 0
                })

            summary_data.append(summary_row)

    results_df = pd.DataFrame(summary_data)
    results_df.to_csv(config.SMALL_UNIVERSE_OUTPUT, index=False)
    log(f"\n  ✓ Saved results to {config.SMALL_UNIVERSE_OUTPUT}")

    return results_df, all_results


def process_large_universe(config):
    """Process large universe (~200 stocks)."""
    log("\n" + "="*80)
    log("STEP 2: PROCESSING LARGE UNIVERSE (~200 STOCKS)")
    log("="*80)

    available_tickers = get_available_tickers_from_folder(config.STOCK_DATA_DIR)
    all_tickers = available_tickers[:config.MAX_LARGE_UNIVERSE_STOCKS]

    log(f"  Found {len(available_tickers)} total tickers in stock_data/")
    log(f"  Processing first {len(all_tickers)} tickers...")

    if not all_tickers:
        log("  ✗ No tickers found")
        return pd.DataFrame()

    ticker_scores = []
    successful = 0
    failed = 0

    for i, ticker in enumerate(all_tickers, 1):
        if i % 20 == 1:
            log(f"\n  Progress: {i}/{len(all_tickers)} ({i*100//len(all_tickers)}%)")

        log(f"    [{i}] {ticker}...", end='')

        df_features, success = load_and_prepare_data(ticker, config)
        if not success or df_features is None:
            log(" SKIP")
            failed += 1
            continue

        model_results = train_and_evaluate_models(df_features, ticker, config)

        best_accuracy = 0
        best_model_type = None

        for model_type in config.MODEL_TYPES:
            if model_results.get(model_type) is None:
                continue

            model_data = model_results[model_type]
            test_metrics = model_data['test_metrics']
            accuracy = test_metrics.get('accuracy', 0)

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model_type = model_type

        if best_model_type:
            log(f" Acc={best_accuracy:.4f}")
            ticker_scores.append({
                'ticker': ticker,
                'accuracy': best_accuracy,
                'model_type': best_model_type,
                'model_results': model_results
            })
            successful += 1
        else:
            log(" FAIL")
            failed += 1

        if len(ticker_scores) >= 20:
            log(f"\n  ✓ Found 20 good candidates, stopping early")
            break

    log(f"\n  Summary: {successful} successful, {failed} failed")

    ticker_scores.sort(key=lambda x: x['accuracy'], reverse=True)
    top_10 = ticker_scores[:10]

    log(f"\n  Top 10 stocks by accuracy:")
    for i, item in enumerate(top_10, 1):
        log(f"    {i}. {item['ticker']}: {item['accuracy']:.4f}")

    top_10_results = []

    for item in top_10:
        ticker = item['ticker']
        model_type = item['model_type']
        model_results = item['model_results']

        if model_results.get(model_type) is None:
            continue

        model_data = model_results[model_type]
        test_metrics = model_data['test_metrics']

        backtest_results = run_backtest_for_ticker(
            ticker=ticker, model=model_data['model'],
            feature_columns=model_data['feature_columns'],
            df_features=model_data['full_df'], config=config
        )

        if backtest_results:
            generate_reports(
                ticker=ticker, model_name=model_type,
                backtest_results=backtest_results,
                ml_metrics=test_metrics, config=config
            )

        summary_row = {
            'Ticker': ticker, 'Model': model_type,
            'Accuracy': test_metrics.get('accuracy', 0),
            'Precision': test_metrics.get('precision', 0),
            'Recall': test_metrics.get('recall', 0),
            'F1_Score': test_metrics.get('f1_score', 0),
            'ROC_AUC': test_metrics.get('roc_auc', 0) if test_metrics.get('roc_auc') else 0,
        }

        if backtest_results:
            summary_row.update({
                'Sharpe_Ratio': backtest_results.get('sharpe_ratio', 0) if backtest_results.get('sharpe_ratio') else 0,
                'Max_Drawdown': backtest_results.get('max_drawdown', 0) if backtest_results.get('max_drawdown') else 0,
                'Total_Return_%': backtest_results.get('return_pct', 0),
                'Win_Ratio': backtest_results.get('win_ratio', 0),
                'Total_Trades': backtest_results.get('total_trades', 0)
            })
        else:
            summary_row.update({
                'Sharpe_Ratio': 0, 'Max_Drawdown': 0,
                'Total_Return_%': 0, 'Win_Ratio': 0, 'Total_Trades': 0
            })

        top_10_results.append(summary_row)

    results_df = pd.DataFrame(top_10_results)
    results_df.to_csv(config.LARGE_UNIVERSE_OUTPUT, index=False)
    log(f"\n  ✓ Saved results to {config.LARGE_UNIVERSE_OUTPUT}")

    return results_df


def generate_best_reports(small_universe_results, all_results, config):
    """Generate reports for the 2 best performing stocks with each model."""
    if small_universe_results.empty:
        return

    for model_type in config.MODEL_TYPES:
        model_df = small_universe_results[small_universe_results['Model'] == model_type]
        if model_df.empty:
            continue

        top_2 = model_df.nlargest(2, 'Accuracy')

        for _, row in top_2.iterrows():
            ticker = row['Ticker']
            if ticker not in all_results:
                continue
            if model_type not in all_results[ticker]:
                continue

            model_data = all_results[ticker][model_type]
            if model_data is None:
                continue

            backtest_results = run_backtest_for_ticker(
                ticker=ticker, model=model_data['model'],
                feature_columns=model_data['feature_columns'],
                df_features=model_data['full_df'], config=config
            )

            if backtest_results:
                generate_reports(
                    ticker=ticker, model_name=model_type,
                    backtest_results=backtest_results,
                    ml_metrics=model_data['test_metrics'], config=config
                )


def main():
    """Main execution function with progress indicators."""
    log("="*80)
    log("STOCK PREDICTION AND TRADING STRATEGY - STARTING")
    log("="*80)

    config = ProjectConfig()
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    small_universe_results, all_results = process_small_universe(config)
    generate_best_reports(small_universe_results, all_results, config)
    large_universe_results = process_large_universe(config)

    if not large_universe_results.empty:
        ranked_by_sharpe = large_universe_results.sort_values('Sharpe_Ratio', ascending=False)
        ranked_by_drawdown = large_universe_results.sort_values('Max_Drawdown', ascending=True)
        ranked_by_sharpe.to_csv('top_10_by_sharpe.csv', index=False)
        ranked_by_drawdown.to_csv('top_10_by_drawdown.csv', index=False)
        log(f"\n  ✓ Saved top_10_by_sharpe.csv")
        log(f"  ✓ Saved top_10_by_drawdown.csv")

    log("\n" + "="*80)
    log("COMPLETE - ALL PROCESSING FINISHED")
    log("="*80)

if __name__ == '__main__':
    main()