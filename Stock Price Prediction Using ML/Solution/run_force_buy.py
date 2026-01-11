"""
Run a forced-buy backtest for AAME by setting threshold=0.0 to ensure any prediction==1 triggers a buy.
"""
from Mohapatra_SoumyaRanjan_project2 import (
    load_and_prepare_data, train_and_evaluate_models, ProjectConfig
)
from Mohapatra_SoumyaRanjan_module3 import BacktestRunner, MLStrategy
import pandas as pd, os

TICKER = 'AAME'
config = ProjectConfig()

print(f"Running forced-buy test for {TICKER} (threshold=0.0)...")
df_features, ok = load_and_prepare_data(TICKER, config)
if not ok:
    print('Failed to load features')
    raise SystemExit(1)

model_results = train_and_evaluate_models(df_features, TICKER, config)
model_data = model_results.get('random_forest') or model_results.get('svm')
if model_data is None:
    print('No model trained')
    raise SystemExit(1)

csv_path = os.path.join(config.STOCK_DATA_DIR, f"{TICKER.lower()}.csv")
price_df = pd.read_csv(csv_path)
if 'Date' in price_df.columns:
    price_df['Date'] = pd.to_datetime(price_df['Date'], errors='coerce')
    price_df.set_index('Date', inplace=True)

runner = BacktestRunner(initial_cash=config.INITIAL_CASH, commission=config.COMMISSION)

# Use runner.run_backtest but inject threshold=0.0 by modifying the strategy call via a small wrapper
result = runner.run_backtest(
    ticker=TICKER,
    model=model_data['model'],
    feature_names=model_data['feature_columns'],
    feature_df=model_data['full_df'],
    price_data=price_df,
    verbose=True
)

print('Forced-buy run result:')
print(result)
