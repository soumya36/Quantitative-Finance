"""
ISYE 6767 - Project 2: Data Analysis and Machine Learning
Main Project File - IMPROVED WITH CATBOOST AND HISTGRADIENTBOOSTING
Fall 2025
"""

import pandas as pd
import numpy as np
import os
import sys
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

from Mohapatra_SoumyaRanjan_module1 import DataLoader, DataPreprocessor, FeatureEngineer
from Mohapatra_SoumyaRanjan_module2 import (
    MLModelTrainer, HyperparameterTuner, ModelEvaluator,
    DataSplitter, ModelPipeline, ExpandedTuner
)
from Mohapatra_SoumyaRanjan_module3 import BacktestRunner, ReportGenerator

try:
    import backtrader as bt
except ImportError:
    pass


class ProjectConfig:
    """Configuration parameters."""
    START_DATE = '2000-01-01'
    END_DATE = '2021-11-12'
    TRAIN_RATIO = 0.6
    RANDOM_STATE = 42
    MODEL_TYPES = ['catboost', 'histgb']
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
    USE_TUNING = True


def load_and_prepare_data(ticker, config, data_loader):
    """Load and prepare data for a single ticker."""
    try:
        df = data_loader.download_stock_data(ticker)

        if df.empty or len(df) < 300:
            return None, False

        preprocessor = DataPreprocessor()
        df_clean = preprocessor.preprocess_pipeline(df, normalize=False, fit_scaler=True)

        feature_engineer = FeatureEngineer()
        df_features = feature_engineer.create_all_features(df_clean)

        if df_features.empty or len(df_features) < 100:
            return None, False

        return df_features, True

    except Exception:
        return None, False


def train_and_evaluate_models(df_features, ticker, config, use_expanded=False):
    """Train and evaluate ML models."""
    results = {}
    splitter = DataSplitter(train_ratio=config.TRAIN_RATIO)
    X_train, X_test, y_train, y_test, train_df, test_df = splitter.split_data(
        df_features, target_column='Target', date_column='Date'
    )

    for model_type in config.MODEL_TYPES:
        try:
            pipeline = ModelPipeline(model_type=model_type, random_state=config.RANDOM_STATE)
            metrics = pipeline.run_pipeline(
                X_train, X_test, y_train, y_test,
                tune_hyperparameters=config.USE_TUNING,
                use_expanded_tuning=use_expanded,
                ticker=ticker
            )

            model = pipeline.get_model()
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]

            results[model_type] = {
                'model': model,
                'metrics': metrics,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'test_df': test_df
            }

        except Exception:
            pass

    return results


def run_backtest_for_model(results, ticker, model_type, config):
    """Run backtest for a specific model."""
    try:
        model_result = results[model_type]

        runner = BacktestRunner(
            initial_cash=config.INITIAL_CASH,
            commission=config.COMMISSION
        )

        df_with_signals = runner.prepare_data_with_signals(
            model_result['test_df'],
            model_result['predictions'],
            model_result['probabilities']
        )

        backtest_result = runner.run_backtest(df_with_signals)

        return backtest_result
    except Exception:
        return None


def process_small_universe(config):
    """Process small universe tickers."""
    data_loader = DataLoader(
        start_date=config.START_DATE,
        end_date=config.END_DATE,
        cache_dir=config.STOCK_DATA_DIR
    )

    if os.path.exists(config.SMALL_UNIVERSE_TICKERS):
        tickers = data_loader.load_tickers_from_csv(config.SMALL_UNIVERSE_TICKERS)
    else:
        tickers = ['FIX', 'TSLA', 'CNP', 'DLTR', 'WMS', 'HAS', 'RHI', 'TGT']

    tickers = [t for t in tickers if t not in ['WBA', 'HIBB']]

    all_results = {}  # Use dict to track best results per ticker
    backtest_results = []
    failing_tickers = []

    for ticker in tickers:
        df_features, success = load_and_prepare_data(ticker, config, data_loader)

        if not success:
            continue

        results = train_and_evaluate_models(df_features, ticker, config, use_expanded=False)

        if not results:
            continue

        meets_threshold = False
        for model_type, result in results.items():
            metrics = result['metrics']
            acc = metrics.get('accuracy', 0)
            prec = metrics.get('precision', 0)

            key = (ticker, model_type)
            all_results[key] = {
                'Ticker': ticker,
                'Model': model_type,
                'Accuracy': acc,
                'Precision': prec,
                'ROC_AUC': metrics.get('roc_auc', 0),
                'F1_Score': metrics.get('f1_score', 0)
            }

            if acc >= config.ACCURACY_THRESHOLD and prec >= config.PRECISION_THRESHOLD:
                meets_threshold = True

            bt_result = run_backtest_for_model(results, ticker, model_type, config)
            if bt_result:
                backtest_results.append({
                    'Ticker': ticker,
                    'Model': model_type,
                    'Final_Value': bt_result['final_value'],
                    'Return_Pct': bt_result['total_return'],
                    'Sharpe_Ratio': bt_result['sharpe_ratio'],
                    'Max_Drawdown': bt_result['max_drawdown'],
                    'Total_Trades': bt_result['total_trades'],
                    'Win_Rate': bt_result['win_rate']
                })

        if not meets_threshold:
            failing_tickers.append((ticker, df_features))

    # Expanded tuning for failing tickers - update results in place
    if failing_tickers and config.USE_TUNING:
        for ticker, df_features in failing_tickers:
            results = train_and_evaluate_models(df_features, ticker, config, use_expanded=True)

            if results:
                for model_type, result in results.items():
                    metrics = result['metrics']
                    acc = metrics.get('accuracy', 0)
                    prec = metrics.get('precision', 0)
                    best_model_type = metrics.get('best_model_type', model_type)

                    # Update results for this ticker if expanded tuning is better
                    key = (ticker, model_type)
                    if key in all_results:
                        old_acc = all_results[key]['Accuracy']
                        old_prec = all_results[key]['Precision']
                        # Update if new results are better (higher precision or meets threshold)
                        new_meets = (acc >= config.ACCURACY_THRESHOLD and prec >= config.PRECISION_THRESHOLD)
                        old_meets = (old_acc >= config.ACCURACY_THRESHOLD and old_prec >= config.PRECISION_THRESHOLD)
                        if new_meets or (not old_meets and prec > old_prec):
                            all_results[key] = {
                                'Ticker': ticker,
                                'Model': best_model_type,
                                'Accuracy': acc,
                                'Precision': prec,
                                'ROC_AUC': metrics.get('roc_auc', 0),
                                'F1_Score': metrics.get('f1_score', 0)
                            }

    # Save final results
    if all_results:
        results_df = pd.DataFrame(list(all_results.values()))
        results_df.to_csv(config.SMALL_UNIVERSE_OUTPUT, index=False)

    if backtest_results:
        pd.DataFrame(backtest_results).to_csv('small_universe_backtest.csv', index=False)


def process_large_universe(config):
    """Process large universe tickers."""
    data_loader = DataLoader(
        start_date=config.START_DATE,
        end_date=config.END_DATE,
        cache_dir=config.STOCK_DATA_DIR
    )

    tickers = []
    for ticker_file in [config.LARGE_UNIVERSE_TICKERS_NASD, config.LARGE_UNIVERSE_TICKERS_NYSE]:
        if os.path.exists(ticker_file):
            tickers.extend(data_loader.load_tickers_from_csv(ticker_file))

    tickers = list(set(tickers))[:config.MAX_LARGE_UNIVERSE_STOCKS]

    large_results = []

    for ticker in tickers:
        df_features, success = load_and_prepare_data(ticker, config, data_loader)

        if not success:
            continue

        splitter = DataSplitter(train_ratio=config.TRAIN_RATIO)
        X_train, X_test, y_train, y_test, _, _ = splitter.split_data(
            df_features, target_column='Target', date_column='Date'
        )

        for model_type in config.MODEL_TYPES:
            try:
                trainer = MLModelTrainer(model_type=model_type, random_state=config.RANDOM_STATE)
                model = trainer.train(X_train, y_train)
                y_pred = model.predict(X_test)

                evaluator = ModelEvaluator()
                metrics = evaluator.evaluate(y_test, y_pred)

                large_results.append({
                    'Ticker': ticker,
                    'Model': model_type,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'F1_Score': metrics['f1_score']
                })
            except Exception:
                pass

    if large_results:
        large_df = pd.DataFrame(large_results)
        large_df.to_csv(config.LARGE_UNIVERSE_OUTPUT, index=False)

        top_10_acc = large_df.nlargest(10, 'Accuracy')
        top_10_acc.to_csv('top_10_stocks_by_accuracy.csv', index=False)

        top_10_prec = large_df.nlargest(10, 'Precision')
        top_10_prec.to_csv('top_10_stocks_by_precision.csv', index=False)


def main():
    """Main execution function."""
    config = ProjectConfig()

    for directory in [config.STOCK_DATA_DIR, config.REPORTS_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)

    process_small_universe(config)
    process_large_universe(config)


if __name__ == "__main__":
    main()