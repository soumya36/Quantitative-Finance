"""
Diagnostic runner to force fixed-size buys and print order objects to diagnose why trades are not executing.
Runs a single focused backtest using the project's BacktestRunner and MLStrategy but forces size=1.
"""

import os
import pandas as pd
from Mohapatra_SoumyaRanjan_project2 import ProjectConfig, load_data_from_csv, load_and_prepare_data, train_and_evaluate_models, run_backtest_for_ticker
from Mohapatra_SoumyaRanjan_module3 import BacktestRunner, MLStrategy

CONFIG_TICKER = 'AAME'


def run_diagnostic(ticker=CONFIG_TICKER):
    config = ProjectConfig()

    # Load and prepare features
    df_features, ok = load_and_prepare_data(ticker, config)
    if not ok or df_features is None:
        print(f"Diagnostic: Failed to load/prepare features for {ticker}")
        return

    # Train models (fast mode)
    models = train_and_evaluate_models(df_features, ticker, config)
    if not models:
        print("Diagnostic: Model training returned no results")
        return

    # Pick a model (random_forest if available)
    model_entry = models.get('random_forest') or next((v for v in models.values() if v), None)
    if not model_entry:
        print("Diagnostic: No trained model found")
        return

    model = model_entry['model']
    feature_cols = model_entry['feature_columns']

    # Load price data
    csv_path = os.path.join(config.STOCK_DATA_DIR, f"{ticker.lower()}.csv")
    if not os.path.exists(csv_path):
        print(f"Diagnostic: Price CSV not found: {csv_path}")
        return

    price_df = pd.read_csv(csv_path)
    if 'Date' in price_df.columns:
        price_df['Date'] = pd.to_datetime(price_df['Date'], errors='coerce')
        price_df = price_df.set_index('Date')

    # Prepare feature_df: ensure Date index
    fd = df_features.copy()
    if 'Date' in fd.columns:
        fd['Date'] = pd.to_datetime(fd['Date'], errors='coerce').dt.normalize()
        fd = fd.set_index('Date')

    # Use BacktestRunner directly but force strategy size to 1 by adding a wrapper strategy class
    # We'll monkey-patch MLStrategy to set default size=1 and print order objects
    original_init = MLStrategy.__init__

    def patched_init(self):
        original_init(self)
        # Force size to 1
        self.params.size = 1

        # Add immediate post-order print by wrapping buy/sell methods
        # Save originals
        self._orig_buy = getattr(self, 'buy')
        self._orig_sell = getattr(self, 'sell')

        def buy_and_print(*args, **kwargs):
            ord_obj = self._orig_buy(*args, **kwargs)
            try:
                print(f"DIAG: Submitted BUY order object: {ord_obj}")
            except Exception as e:
                print(f"DIAG: Could not print order object: {e}")
            return ord_obj

        def sell_and_print(*args, **kwargs):
            ord_obj = self._orig_sell(*args, **kwargs)
            try:
                print(f"DIAG: Submitted SELL order object: {ord_obj}")
            except Exception as e:
                print(f"DIAG: Could not print order object: {e}")
            return ord_obj

        self.buy = buy_and_print
        self.sell = sell_and_print

    # Patch
    MLStrategy.__init__ = patched_init

    try:
        runner = BacktestRunner(initial_cash=config.INITIAL_CASH, commission=config.COMMISSION)
        result = runner.run_backtest(
            ticker=ticker,
            model=model,
            feature_names=feature_cols,
            feature_df=fd,
            price_data=price_df,
            verbose=True
        )
        print("Diagnostic result:", result)
    finally:
        # Restore MLStrategy.__init__ to original to avoid side effects
        MLStrategy.__init__ = original_init


if __name__ == '__main__':
    run_diagnostic()
