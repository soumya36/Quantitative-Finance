"""
Quick diagnostic to see why backtests are failing
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import sys
sys.path.append('/Users/som/Desktop/Georgia Tech/Semester-1/Design & Implementation of Systems/Homework/Interim Project 2/Solution')

from Mohapatra_SoumyaRanjan_module1 import StockDataLoader
from Mohapatra_SoumyaRanjan_module2 import FeatureEngineer, ModelTrainer
from Mohapatra_SoumyaRanjan_module3 import MLStrategy, BacktestRunner

import backtrader as bt

# Test with one stock
ticker = 'AAPL'
print(f"Testing backtest for {ticker}...")

# Load data
loader = StockDataLoader('stock_data')
price_df = loader.load_stock_data(ticker)
print(f"✓ Loaded price data: {price_df.shape}")

# Engineer features
engineer = FeatureEngineer()
feature_df = engineer.create_features(price_df, ticker)
print(f"✓ Created features: {feature_df.shape}")
print(f"  Feature columns: {list(feature_df.columns)[:10]}...")
print(f"  Index type: {type(feature_df.index)}")
print(f"  Index sample: {feature_df.index[:3].tolist()}")

# Train model
trainer = ModelTrainer()
X_train, X_test, y_train, y_test = trainer.prepare_data(feature_df, train_size=0.8)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print(f"✓ Trained model")

# Get feature names
feature_names = [col for col in feature_df.columns if col not in ['Date', 'Target']]
print(f"✓ Feature names: {len(feature_names)} features")

# Prepare data for backtest
feature_df_for_bt = feature_df.copy()
if 'Date' in feature_df_for_bt.columns:
    feature_df_for_bt = feature_df_for_bt.set_index('Date')
feature_df_for_bt.index = pd.to_datetime(feature_df_for_bt.index)
print(f"✓ Prepared feature_df for backtest: {feature_df_for_bt.shape}")
print(f"  Index type: {type(feature_df_for_bt.index)}")
print(f"  Index name: {feature_df_for_bt.index.name}")

# Prepare price data for backtest
price_df_for_bt = price_df.copy()
price_df_for_bt.index = pd.to_datetime(price_df_for_bt.index)
print(f"✓ Prepared price_df for backtest: {price_df_for_bt.shape}")

# Now try to run backtest with verbose error handling
print("\n" + "="*80)
print("RUNNING BACKTEST...")
print("="*80)

try:
    # Initialize cerebro
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(100000)
    cerebro.broker.setcommission(commission=0.001)
    
    # Create data feed
    print("Creating data feed...")
    data = bt.feeds.PandasData(
        dataname=price_df_for_bt,
        datetime=None,
        open='Open',
        high='High',
        low='Low',
        close='Close',
        volume='Volume',
        openinterest=-1
    )
    data._name = ticker
    cerebro.adddata(data)
    print("✓ Data feed created")
    
    # Add strategy
    print("Adding strategy...")
    cerebro.addstrategy(
        MLStrategy,
        model=model,
        feature_names=feature_names,
        feature_df=feature_df_for_bt,
        threshold=0.5,
        size=None,
        verbose=True  # Enable verbose mode
    )
    print("✓ Strategy added")
    
    # Add analyzers
    print("Adding analyzers...")
    cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
    print("✓ Analyzers added")
    
    # Run backtest
    print("\nRunning cerebro.run()...")
    results = cerebro.run()[0]
    print("✓ Backtest completed!")
    
    # Extract metrics
    final_value = cerebro.broker.getvalue()
    print(f"\nFinal value: ${final_value:,.2f}")
    
except Exception as e:
    print(f"\n❌ BACKTEST FAILED!")
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {str(e)}")
    
    # Print full traceback
    import traceback
    print("\nFull traceback:")
    print(traceback.format_exc())
