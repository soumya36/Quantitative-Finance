"""
Module 3: Trading Strategy Implementation and Backtesting
Contains: MLStrategy, BacktestRunner, ReportGenerator
Author: Soumya Ranjan Mohapatra
Course: ISYE 6767 - Computational Finance

FIXES: Proper date alignment between BackTrader data feed and feature DataFrame
"""

# ==============================================================================
# IMPORTS
# ==============================================================================
import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# BackTrader imports
try:
    import backtrader as bt
except ImportError:
    pass

# Reporting imports
try:
    import quantstats as qs
except ImportError:
    pass

try:
    import pyfolio as pf
except ImportError:
    pass


# ==============================================================================
# SECTION 1: ML-BASED TRADING STRATEGY (FIXED)
# ==============================================================================

class MLStrategy(bt.Strategy):
    """
    Machine Learning based trading strategy for BackTrader.
    Uses ML model predictions to generate buy/sell signals.

    CRITICAL FIX: Properly handles date alignment between BackTrader data feed
    and feature DataFrame by normalizing dates.
    """

    params = (
        ('model', None),           # Trained ML model
        ('feature_names', None),   # List of feature column names
        ('feature_df', None),      # DataFrame with features indexed by date
        ('threshold', 0.5),        # Prediction threshold for buy signal
        ('size', None),            # Position size (shares)
        ('verbose', False),        # Print debug info
    )

    def __init__(self):
        """Initialize strategy with predictions pre-computed."""
        self.order = None
        self.predictions = {}  # date_str -> prediction
        self.predictions_generated = 0
        self.feature_df_rows = 0

        # Get ticker symbol
        self.ticker = self.data._name if hasattr(self.data, '_name') else 'Unknown'

        # Validate inputs
        if self.params.model is None:
            raise ValueError("model parameter is required")
        if self.params.feature_names is None:
            raise ValueError("feature_names parameter is required")
        if self.params.feature_df is None:
            raise ValueError("feature_df parameter is required")

        # Pre-compute predictions for all dates
        feature_df = self.params.feature_df
        self.feature_df_rows = len(feature_df)

        # Generate predictions with error tracking
        prediction_errors = []
        first_error_shown = False
        skipped_nan = 0

        for idx, (date, row) in enumerate(feature_df.iterrows()):
            try:
                # Normalize date to remove time component
                if isinstance(date, str):
                    date = pd.to_datetime(date).normalize()
                else:
                    date = pd.Timestamp(date).normalize()

                # Extract features safely
                try:
                    features = row[self.params.feature_names].values.reshape(1, -1)
                except KeyError as e:
                    if not first_error_shown:
                        print(f"    [{self.ticker}] ⚠️  Feature extraction error: {e}")
                        print(f"        Requested features: {self.params.feature_names[:5]}...")
                        print(f"        Available columns: {list(feature_df.columns)[:10]}...")
                        first_error_shown = True
                    prediction_errors.append(f"Missing feature: {e}")
                    continue

                # Skip rows with NaN features (check safely)
                try:
                    # Convert to numeric if possible, handle non-numeric gracefully
                    features_numeric = pd.to_numeric(features.flatten(), errors='coerce')
                    if np.isnan(features_numeric).any():
                        skipped_nan += 1
                        continue
                except:
                    # If conversion fails, skip this row
                    skipped_nan += 1
                    continue

                # Make prediction
                try:
                    prediction = self.params.model.predict(features)[0]
                except Exception as e:
                    if not first_error_shown:
                        print(f"    [{self.ticker}] ⚠️  Model prediction error: {type(e).__name__}: {str(e)[:150]}")
                        first_error_shown = True
                    prediction_errors.append(f"Prediction failed: {type(e).__name__}")
                    continue

                # Store as date string for reliable lookup
                date_str = date.strftime('%Y-%m-%d')
                self.predictions[date_str] = prediction
                self.predictions_generated += 1

            except Exception as e:
                # Generic row error
                if not first_error_shown:
                    print(f"    [{self.ticker}] ⚠️  Row {idx} error: {type(e).__name__}: {str(e)[:150]}")
                    first_error_shown = True
                prediction_errors.append(f"Row error: {type(e).__name__}")
                continue

        # Debug output
        if self.predictions_generated == 0 and len(prediction_errors) > 0:
            print(f"    [{self.ticker}] ⚠️  ZERO predictions generated from {self.feature_df_rows} rows!")

        if self.params.verbose:
            print(f"    [{self.ticker}] Init: {self.feature_df_rows} rows, "
                  f"{self.predictions_generated} predictions, {skipped_nan} skipped (NaN)")

            # Diagnostic: show sample prediction keys and types
            try:
                sample_keys = list(self.predictions.keys())[:10]
                sample_vals = [self.predictions[k] for k in sample_keys]
                print(f"    [{self.ticker}] Prediction keys sample: {sample_keys}")
                print(f"    [{self.ticker}] Prediction types sample: {[type(v).__name__ for v in sample_vals]}")
                print(f"    [{self.ticker}] Prediction values sample: {sample_vals}")
            except Exception as e:
                print(f"    [{self.ticker}] Diagnostic dump failed: {type(e).__name__}: {str(e)[:120]}")

    def notify_order(self, order):
        """Track order status."""
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status in [order.Completed]:
            if order.isbuy():
                print(f'    [{self.ticker}] BUY EXECUTED: {self.data.datetime.date(0)}, Price: {order.executed.price:.2f}, Size: {order.executed.size}')
            elif order.issell():
                print(f'    [{self.ticker}] SELL EXECUTED: {self.data.datetime.date(0)}, Price: {order.executed.price:.2f}, Size: {order.executed.size}')

        # Capture partial fills or rejected orders
        if order.status in [order.Rejected, order.Canceled]:
            print(f'    [{self.ticker}] ORDER {order.Status[order.status]} at {self.data.datetime.date(0)}')

        self.order = None

    def notify_trade(self, trade):
        """Notify when a trade is closed/opened."""
        if trade.isclosed:
            pnl = trade.pnlcomm
            print(f'    [{self.ticker}] TRADE CLOSED | PnL (net): {pnl:.2f} | Size: {trade.size} | Price: {trade.price}')
        else:
            # trade opened
            if trade.size != 0:
                print(f'    [{self.ticker}] TRADE OPENED | Size: {trade.size} | Price: {trade.price}')

    def next(self):
        """Execute trading logic on each bar."""
        # Skip if pending order
        if self.order:
            return

        # Get current date and normalize
        current_date = self.data.datetime.date(0)
        date_str = current_date.strftime('%Y-%m-%d')

        # Get prediction for current date
        prediction = self.predictions.get(date_str)

        if prediction is None:
            return  # No prediction available for this date

        # Decide planned action for debug purposes
        planned_action = 'HOLD'
        if not self.position:  # Not in the market
            if prediction > self.params.threshold:
                planned_action = 'BUY'
        else:  # In the market
            if prediction <= self.params.threshold:
                planned_action = 'SELL'

        # Verbose per-bar logging
        if self.params.verbose:
            cash = getattr(self.broker, 'getcash', lambda: 0)()
            pos_size = getattr(self.position, 'size', 0)
            try:
                price = float(self.data.close[0])
            except Exception:
                price = None
            print(f"    [{self.ticker}] {date_str} | Pred={prediction} | Prob=? | Pos={pos_size} | Cash={cash:.2f} | Action={planned_action} | Price={price}")

        # Trading logic (execute)
        if planned_action == 'BUY':
            # Compute intended size. If size parameter is provided, use it.
            try:
                size = int(self.params.size) if self.params.size else int(self.broker.getcash() / float(self.data.close[0]))
            except Exception:
                size = 0

            # Defensive fallback: avoid submitting zero-size orders.
            if size <= 0:
                # Attempt a minimal buy of 1 share if cash and price permit
                try:
                    price = float(self.data.close[0])
                    if price > 0 and self.broker.getcash() >= price:
                        size = 1
                except Exception:
                    size = 0

            if size > 0:
                self.order = self.buy(size=size)
        elif planned_action == 'SELL':
            # Sell whole position
            if getattr(self.position, 'size', 0) > 0:
                self.order = self.sell(size=self.position.size)


# ==============================================================================
# SECTION 2: STRATEGY ANALYZER
# ==============================================================================

class StrategyAnalyzer:
    """
    Analyzes trading strategy performance and generates metrics.
    Works with backtest results to compute statistics.
    """

    def __init__(self, results_df=None):
        """
        Initialize strategy analyzer.

        Args:
            results_df: DataFrame with backtest results (optional)
        """
        self.results_df = results_df if results_df is not None else pd.DataFrame()

    def analyze_performance(self, returns_series):
        """
        Analyze performance metrics from returns series.

        Args:
            returns_series: Series of returns

        Returns:
            dict: Performance metrics
        """
        if len(returns_series) == 0:
            return {}

        total_return = (1 + returns_series).prod() - 1
        annual_return = returns_series.mean() * 252  # Annualized
        annual_volatility = returns_series.std() * np.sqrt(252)
        sharpe_ratio = annual_return / annual_volatility if annual_volatility != 0 else 0

        # Calculate max drawdown
        cumulative = (1 + returns_series).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()

        metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'num_periods': len(returns_series)
        }

        return metrics

    def compare_strategies(self, strategy_results):
        """
        Compare multiple strategies.

        Args:
            strategy_results: Dict of {strategy_name: results_dict}

        Returns:
            DataFrame: Comparison table
        """
        if not strategy_results:
            return pd.DataFrame()

        comparison_data = []
        for name, results in strategy_results.items():
            comparison_data.append({
                'strategy': name,
                **results
            })

        df = pd.DataFrame(comparison_data)
        return df.set_index('strategy')

    def get_summary_statistics(self):
        """
        Get summary statistics from results DataFrame.

        Returns:
            dict: Summary statistics
        """
        if self.results_df.empty:
            return {}

        summary = {
            'count': len(self.results_df),
            'mean_return': self.results_df.get('total_return', pd.Series()).mean(),
            'median_return': self.results_df.get('total_return', pd.Series()).median(),
            'std_return': self.results_df.get('total_return', pd.Series()).std(),
            'min_return': self.results_df.get('total_return', pd.Series()).min(),
            'max_return': self.results_df.get('total_return', pd.Series()).max(),
        }

        return summary


# ==============================================================================
# SECTION 3: BACKTEST RUNNER
# ==============================================================================

class BacktestRunner:
    """
    Runs backtests for multiple stocks using MLStrategy.
    Handles portfolio-level analysis and reporting.
    """

    def __init__(self, initial_cash=100000, commission=0.001):
        """
        Initialize backtest runner.

        Args:
            initial_cash: Starting cash for backtests
            commission: Trading commission rate
        """
        self.initial_cash = initial_cash
        self.commission = commission
        self.results = {}

    def run_backtest(self, ticker, model, feature_names, feature_df,
                     price_data, start_date=None, end_date=None, verbose=False):
        """
        Run backtest for a single stock.

        Args:
            ticker: Stock ticker symbol
            model: Trained ML model
            feature_names: List of feature column names
            feature_df: DataFrame with features
            price_data: DataFrame with OHLCV data
            start_date: Start date for backtest (optional)
            end_date: End date for backtest (optional)
            verbose: Print debug info

        Returns:
            dict: Backtest results
        """
        try:
            # Initialize cerebro
            cerebro = bt.Cerebro()
            cerebro.broker.setcash(self.initial_cash)
            cerebro.broker.setcommission(commission=self.commission)

            # Prepare price data
            price_df = price_data.copy()
            price_df.index = pd.to_datetime(price_df.index)

            # Defensive cleansing: ensure OHLCV columns are numeric
            ohlcv_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_cols = [c for c in ohlcv_cols if c not in price_df.columns]
            if missing_cols:
                # Try to detect lowercase or alternative names
                for c in missing_cols:
                    alt = c.lower()
                    if alt in price_df.columns:
                        price_df[c] = price_df[alt]

            # Coerce to numeric and count invalid rows
            before_rows = len(price_df)
            for c in ohlcv_cols:
                if c in price_df.columns:
                    price_df[c] = pd.to_numeric(price_df[c], errors='coerce')

            # Drop rows missing critical numeric data
            price_df = price_df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
            after_rows = len(price_df)
            removed = before_rows - after_rows
            if removed > 0:
                print(f'    [DATA CLEAN] Dropped {removed} rows from price_data due to non-numeric OHLCV')

            # Filter by date range if specified
            if start_date:
                price_df = price_df[price_df.index >= pd.to_datetime(start_date)]
            if end_date:
                price_df = price_df[price_df.index <= pd.to_datetime(end_date)]

            # Normalize and align feature_df dates so MLStrategy.iterrows() yields Timestamps
            try:
                fd = feature_df.copy()
                if 'Date' in fd.columns:
                    fd['Date'] = pd.to_datetime(fd['Date'], errors='coerce').dt.normalize()
                    fd = fd.set_index('Date')
                elif not isinstance(fd.index, pd.DatetimeIndex):
                    # Try to coerce index to datetime
                    try:
                        fd.index = pd.to_datetime(fd.index, errors='coerce').normalize()
                    except Exception:
                        # Reset and try first column as Date
                        fd = fd.reset_index()
                        fd.iloc[:, 0] = pd.to_datetime(fd.iloc[:, 0], errors='coerce').dt.normalize()
                        fd = fd.set_index(fd.columns[0])

                # Drop rows that cannot be parsed as dates
                fd = fd[~fd.index.isna()]
                feature_df = fd
            except Exception:
                # if normalization fails, continue with original feature_df
                pass

            # Create data feed
            data = bt.feeds.PandasData(
                dataname=price_df,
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

            # Add strategy
            cerebro.addstrategy(
                MLStrategy,
                model=model,
                feature_names=feature_names,
                feature_df=feature_df,
                threshold=0.5,
                size=None,
                verbose=verbose
            )

            # Add analyzers
            cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
            cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
            cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
            cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')

            # Run backtest
            results = cerebro.run()[0]

            # Extract metrics
            final_value = cerebro.broker.getvalue()
            total_return = (final_value - self.initial_cash) / self.initial_cash

            # Safely extract analyzer outputs with debug printing
            try:
                sharpe_ratio = results.analyzers.sharpe.get_analysis().get('sharperatio', None)
            except Exception:
                sharpe_ratio = None

            try:
                drawdown_analysis = results.analyzers.drawdown.get_analysis()
                max_drawdown = drawdown_analysis.get('max', {}).get('drawdown', None)
            except Exception:
                max_drawdown = None

            try:
                trade_analysis = results.analyzers.trades.get_analysis()
                total_trades = trade_analysis.get('total', {}).get('total', 0)
                won_trades = trade_analysis.get('won', {}).get('total', 0)
            except Exception:
                total_trades = 0
                won_trades = 0

            win_rate = won_trades / total_trades if total_trades > 0 else 0

            # Debug prints for analyzer summaries
            print(f'    [BACKTEST] Ticker={ticker} | FinalValue={final_value:.2f} | TotalReturn={total_return:.4f} | Sharpe={sharpe_ratio} | MaxDD={max_drawdown} | Trades={total_trades} | WinRate={win_rate:.2f}')

            result = {
                'ticker': ticker,
                'initial_value': self.initial_cash,
                'final_value': final_value,
                'total_return': total_return,
                'sharpe_ratio': sharpe_ratio if sharpe_ratio is not None else 0,
                'max_drawdown': max_drawdown if max_drawdown is not None else 0,
                'total_trades': total_trades,
                'win_rate': win_rate,
                'success': True
            }

            self.results[ticker] = result
            return result

        except Exception as e:
            error_result = {
                'ticker': ticker,
                'success': False,
                'error': str(e)
            }
            self.results[ticker] = error_result
            return error_result

    def get_results_df(self):
        """Get results as DataFrame."""
        if not self.results:
            return pd.DataFrame()

        results_list = []
        for ticker, result in self.results.items():
            if result.get('success', False):
                results_list.append(result)

        if not results_list:
            return pd.DataFrame()

        df = pd.DataFrame(results_list)
        df = df.set_index('ticker')
        return df


# ==============================================================================
# SECTION 4: REPORT GENERATOR
# ==============================================================================

class ReportGenerator:
    """
    Generates performance reports from backtest results.
    Creates tables and metrics summaries.
    """

    def __init__(self, results_df):
        """
        Initialize report generator.

        Args:
            results_df: DataFrame with backtest results
        """
        self.results_df = results_df

    def generate_summary_report(self):
        """
        Generate summary statistics report.

        Returns:
            dict: Summary statistics
        """
        if self.results_df.empty:
            return {}

        summary = {
            'num_stocks': len(self.results_df),
            'avg_return': self.results_df['total_return'].mean(),
            'median_return': self.results_df['total_return'].median(),
            'std_return': self.results_df['total_return'].std(),
            'avg_sharpe': self.results_df['sharpe_ratio'].mean(),
            'avg_max_drawdown': self.results_df['max_drawdown'].mean(),
            'avg_trades': self.results_df['total_trades'].mean(),
            'avg_win_rate': self.results_df['win_rate'].mean(),
            'positive_returns': (self.results_df['total_return'] > 0).sum(),
            'negative_returns': (self.results_df['total_return'] <= 0).sum(),
        }

        return summary

    def generate_table(self, top_n=10):
        """
        Generate performance table.

        Args:
            top_n: Number of top performers to show

        Returns:
            DataFrame: Formatted results table
        """
        if self.results_df.empty:
            return pd.DataFrame()

        # Sort by return
        df_sorted = self.results_df.sort_values('total_return', ascending=False)

        # Select top N
        df_top = df_sorted.head(top_n)

        # Format for display
        df_display = df_top[[
            'total_return', 'sharpe_ratio', 'max_drawdown',
            'total_trades', 'win_rate'
        ]].copy()

        df_display['total_return'] = df_display['total_return'].map('{:.2%}'.format)
        df_display['sharpe_ratio'] = df_display['sharpe_ratio'].map('{:.2f}'.format)
        df_display['max_drawdown'] = df_display['max_drawdown'].map('{:.2%}'.format)
        df_display['win_rate'] = df_display['win_rate'].map('{:.2%}'.format)

        return df_display

    def save_report(self, filepath, format='csv'):
        """
        Save report to file.

        Args:
            filepath: Output file path
            format: Output format ('csv' or 'excel')
        """
        if self.results_df.empty:
            return

        if format == 'csv':
            self.results_df.to_csv(filepath)
        elif format == 'excel':
            self.results_df.to_excel(filepath)
        else:
            raise ValueError(f"Unsupported format: {format}")


# ==============================================================================
# END OF MODULE
# ==============================================================================