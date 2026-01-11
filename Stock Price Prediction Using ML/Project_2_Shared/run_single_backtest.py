"""
Small runner to perform a focused backtest for a single ticker (AAME)
Uses the project modules and the workspace virtualenv Python.
"""

from Mohapatra_SoumyaRanjan_project2 import (
    load_and_prepare_data, train_and_evaluate_models, ProjectConfig, run_backtest_for_ticker
)
import os

TICKER = 'AAME'

config = ProjectConfig()

print(f"Preparing data for {TICKER} using project loader...")
df_features, success = load_and_prepare_data(TICKER, config)
if not success or df_features is None:
    print(f"Data for {TICKER} is unavailable or corrupted according to project checks. Aborting.")
    raise SystemExit(1)

print(f"  -> Features ready: {df_features.shape}")

print("Training and evaluating models...")
model_results = train_and_evaluate_models(df_features, TICKER, config)

# Prefer random_forest if available
model_data = model_results.get('random_forest') or model_results.get('svm')
if model_data is None:
    print("No trained model available. Aborting.")
    raise SystemExit(1)

print("Running backtest (using project runner)...")
backtest_results = run_backtest_for_ticker(
    ticker=TICKER,
    model=model_data['model'],
    feature_columns=model_data['feature_columns'],
    df_features=model_data['full_df'],
    config=config
)

print('Backtest result:')
print(backtest_results)
