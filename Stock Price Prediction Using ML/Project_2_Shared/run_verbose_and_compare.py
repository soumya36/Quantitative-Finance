"""
Run a verbose backtest for AAME and a compare run for AAPL.
"""
from Mohapatra_SoumyaRanjan_project2 import (
    load_and_prepare_data, train_and_evaluate_models, ProjectConfig, run_backtest_for_ticker
)
from Mohapatra_SoumyaRanjan_module3 import BacktestRunner

config = ProjectConfig()

def run_ticker_verbose(ticker, verbose=False):
    print(f"\n=== RUN {ticker} (verbose={verbose}) ===")
    df_features, ok = load_and_prepare_data(ticker, config)
    if not ok:
        print(f"Data for {ticker} failed to load")
        return

    model_results = train_and_evaluate_models(df_features, ticker, config)
    model_data = model_results.get('random_forest') or model_results.get('svm')
    if model_data is None:
        print(f"No model for {ticker}")
        return

    # Load price data and set index, similar to project runner
    import pandas as pd, os
    csv_path = os.path.join(config.STOCK_DATA_DIR, f"{ticker.lower()}.csv")
    price_df = pd.read_csv(csv_path)
    if 'Date' in price_df.columns:
        price_df['Date'] = pd.to_datetime(price_df['Date'], errors='coerce')
        price_df.set_index('Date', inplace=True)

    runner = BacktestRunner(initial_cash=config.INITIAL_CASH, commission=config.COMMISSION)

    # Call run_backtest with verbose flag passed to strategy
    result = runner.run_backtest(
        ticker=ticker,
        model=model_data['model'],
        feature_names=model_data['feature_columns'],
        feature_df=model_data['full_df'],
        price_data=price_df,
        verbose=verbose
    )

    print(f"Result for {ticker}: {result}\n")

if __name__ == '__main__':
    run_ticker_verbose('AAME', verbose=True)
    run_ticker_verbose('AAPL', verbose=False)
