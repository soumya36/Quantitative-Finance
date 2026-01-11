"""
Module 3: Trading Strategy Implementation and Backtesting (FIXED VERSION)
Contains: MLStrategy, BacktestRunner, ReportGenerator
Author: Soumya Ranjan Mohapatra
Course: ISYE 6767 - Computational Finance

FIX: Proper date alignment between BackTrader data feed and feature DataFrame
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
    and feature DataFrame by using datetime index matching.
    """

    params = (
        ('model', None),  # Trained ML model
        ('features', None),  # List of feature column names
        ('feature_data', None),  # DataFrame with all features (MUST have DateTimeIndex)
        ('printlog', False),  # Print trade logs
    )

    def __init__(self):
        """Initialize the strategy."""
        # Keep reference to close price
        self.dataclose = self.datas[0].close
        self.dataopen = self.datas[0].open

        # Track order and trade information
        self.order = None
        self.buyprice = None
        self.buycomm = None

        # Track performance
        self.trade_count = 0
        self.winning_trades = 0
        self.losing_trades = 0

        # Store feature data and model
        self.feature_df = self.params.feature_data
        self.feature_names = self.params.features
        self.model = self.params.model

        # CRITICAL FIX: Ensure feature_df has DateTimeIndex
        if self.feature_df is not None:
            if not isinstance(self.feature_df.index, pd.DatetimeIndex):
                # If Date column exists, set it as index
                if 'Date' in self.feature_df.columns:
                    self.feature_df['Date'] = pd.to_datetime(self.feature_df['Date'])
                    self.feature_df = self.feature_df.set_index('Date')
                else:
                    # Assume first column is date
                    self.feature_df.iloc[:, 0] = pd.to_datetime(self.feature_df.iloc[:, 0])
                    self.feature_df = self.feature_df.set_index(self.feature_df.columns[0])

            # Remove any timezone info for matching
            if self.feature_df.index.tz is not None:
                self.feature_df.index = self.feature_df.index.tz_localize(None)

    def notify_order(self, order):
        """
        Notification of order status.
        """
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status in [order.Completed]:
            if order.isbuy():
                self.buyprice = order.executed.price
                self.buycomm = order.executed.comm

            self.order = None

        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            pass

    def notify_trade(self, trade):
        """
        Notification of closed trades.
        """
        if not trade.isclosed:
            return

        self.trade_count += 1

        if trade.pnl > 0:
            self.winning_trades += 1
        else:
            self.losing_trades += 1

    def next(self):
        """
        Main strategy logic - called for each bar in the data feed.

        CRITICAL FIX: Uses datetime matching to find features for current bar.
        """
        # Avoid pending orders
        if self.order:
            return

        # CRITICAL FIX: Get current bar date from BackTrader
        current_dt = self.datas[0].datetime.date(0)
        current_dt = pd.Timestamp(current_dt)

        # CRITICAL FIX: Check if we have features for this date
        if self.feature_df is None or current_dt not in self.feature_df.index:
            # No features available for this date - skip trading
            return

        # CRITICAL FIX: Get features for current date using datetime index
        try:
            current_features = self.feature_df.loc[current_dt, self.feature_names]

            # Handle missing values
            if current_features.isnull().any():
                return

            # Convert to numpy array and reshape for prediction
            X = current_features.values.reshape(1, -1)

            # Get prediction from ML model
            prediction = self.model.predict(X)[0]

        except (KeyError, IndexError, ValueError):
            # If any error in feature extraction or prediction, skip this bar
            return

        # Trading logic based on prediction
        if not self.position:
            # Not in market - look for entry signal
            if prediction == 1:  # Predict price will go up
                # Buy signal
                self.order = self.buy()

        else:
            # Already in market - look for exit signal
            if prediction == 0:  # Predict price will go down
                # Sell signal
                self.order = self.sell()


# ==============================================================================
# SECTION 2: BACKTEST RUNNER (UPDATED)
# ==============================================================================

class BacktestRunner:
    """
    Runs backtests using BackTrader with ML strategies.
    """

    def __init__(self, initial_cash=100000.0, commission=0.001):
        """
        Initialize the backtest runner.

        Args:
            initial_cash (float): Starting cash
            commission (float): Commission rate
        """
        self.initial_cash = initial_cash
        self.commission = commission
        self.cerebro = None

    def setup_cerebro(self):
        """
        Set up BackTrader Cerebro engine.
        """
        self.cerebro = bt.Cerebro()
        self.cerebro.broker.setcash(self.initial_cash)
        self.cerebro.broker.setcommission(commission=self.commission)

        # Add analyzers
        self.cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe',
                                 riskfreerate=0.0, annualize=True)
        self.cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
        self.cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
        self.cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')

    def run_backtest(self, csv_file, ticker, model, feature_names, feature_df):
        """
        Run backtest for a single stock.

        CRITICAL FIX: Ensures feature_df is properly indexed by date.

        Args:
            csv_file (str): Path to CSV file with stock data
            ticker (str): Stock ticker symbol
            model: Trained ML model
            feature_names (list): List of feature column names
            feature_df (pd.DataFrame): DataFrame with features (must have Date column or DateTimeIndex)

        Returns:
            dict: Backtest results or None if error
        """
        try:
            # CRITICAL FIX: Prepare feature DataFrame with proper DateTimeIndex
            if not isinstance(feature_df.index, pd.DatetimeIndex):
                if 'Date' in feature_df.columns:
                    feature_df = feature_df.copy()
                    feature_df['Date'] = pd.to_datetime(feature_df['Date'])
                    feature_df = feature_df.set_index('Date')
                else:
                    # Assume first column is date
                    feature_df = feature_df.copy()
                    feature_df.iloc[:, 0] = pd.to_datetime(feature_df.iloc[:, 0])
                    feature_df = feature_df.set_index(feature_df.columns[0])

            # Remove timezone if present
            if feature_df.index.tz is not None:
                feature_df.index = feature_df.index.tz_localize(None)

            # Setup cerebro
            self.setup_cerebro()

            # Load data from CSV
            # Import CustomCSVData from module1
            from Mohapatra_SoumyaRanjan_module1 import CustomCSVData

            data = CustomCSVData(
                dataname=csv_file,
                fromdate=feature_df.index.min(),  # Start from first available feature date
                todate=feature_df.index.max(),  # End at last available feature date
                datetime=0,
                open=1,
                high=2,
                low=3,
                close=4,
                volume=5,
                openinterest=-1
            )

            self.cerebro.adddata(data)

            # Add strategy with feature data
            self.cerebro.addstrategy(
                MLStrategy,
                model=model,
                features=feature_names,
                feature_data=feature_df
            )

            # Run backtest
            results = self.cerebro.run()
            strategy = results[0]

            # Get final portfolio value
            final_value = self.cerebro.broker.getvalue()
            pnl = final_value - self.initial_cash
            return_pct = (pnl / self.initial_cash) * 100

            # Get analyzer results
            sharpe = strategy.analyzers.sharpe.get_analysis()
            drawdown = strategy.analyzers.drawdown.get_analysis()
            returns = strategy.analyzers.returns.get_analysis()
            trades = strategy.analyzers.trades.get_analysis()

            # Extract metrics
            sharpe_ratio = sharpe.get('sharperatio', None)
            max_dd = drawdown.get('max', {}).get('drawdown', 0.0)
            max_dd_period = drawdown.get('max', {}).get('len', 0)

            total_return = returns.get('rtot', 0.0) * 100
            avg_return = returns.get('ravg', 0.0) * 100

            total_trades = trades.get('total', {}).get('total', 0)
            won_trades = trades.get('won', {}).get('total', 0)
            lost_trades = trades.get('lost', {}).get('total', 0)

            win_ratio = (won_trades / total_trades * 100) if total_trades > 0 else 0.0

            # Compile results
            results_dict = {
                'ticker': ticker,
                'start_value': self.initial_cash,
                'end_value': final_value,
                'pnl': pnl,
                'return_pct': return_pct,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_dd,
                'max_drawdown_period': max_dd_period,
                'total_return': total_return,
                'avg_return': avg_return,
                'total_trades': total_trades,
                'won_trades': won_trades,
                'lost_trades': lost_trades,
                'win_ratio': win_ratio,
                'strategy': strategy,
                'cerebro': self.cerebro
            }

            return results_dict

        except Exception:
            return None


# ==============================================================================
# SECTION 3: REPORT GENERATOR
# ==============================================================================

class ReportGenerator:
    """
    Generates performance reports and visualizations.
    """

    def __init__(self, output_dir='reports'):
        """
        Initialize the report generator.

        Args:
            output_dir (str): Directory to save reports
        """
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def generate_quantstats_report(self, returns, ticker, filename=None):
        """
        Generate QuantStats HTML report.

        Args:
            returns (pd.Series): Series of returns
            ticker (str): Stock ticker
            filename (str): Output filename
        """
        try:
            if filename is None:
                filename = os.path.join(self.output_dir, f'{ticker}_report.html')

            qs.reports.html(returns, output=filename, title=f'{ticker} Trading Strategy')

        except Exception:
            pass

    def generate_custom_html_report(self, results, ticker, model_metrics, filename=None):
        """
        Generate custom HTML report.

        Args:
            results (dict): Backtest results
            ticker (str): Stock ticker
            model_metrics (dict): ML model metrics
            filename (str): Output filename
        """
        if filename is None:
            filename = os.path.join(self.output_dir, f'{ticker}_custom_report.html')

        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>{ticker} Trading Strategy Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .header {{ background-color: #2c3e50; color: white; padding: 20px; text-align: center; }}
        .section {{ background-color: white; margin: 20px 0; padding: 20px; border-radius: 5px; }}
        .metric {{ display: inline-block; margin: 10px; padding: 15px; background-color: #ecf0f1; border-radius: 5px; }}
        .metric-label {{ font-weight: bold; color: #34495e; }}
        .metric-value {{ font-size: 24px; color: #2980b9; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #34495e; color: white; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{ticker} Trading Strategy Report</h1>
        <p>ML-Based Trading Strategy Performance</p>
    </div>

    <div class="section">
        <h2>Trading Performance</h2>
        <div class="metric">
            <div class="metric-label">Total Return</div>
            <div class="metric-value">{results['return_pct']:.2f}%</div>
        </div>
        <div class="metric">
            <div class="metric-label">Sharpe Ratio</div>
            <div class="metric-value">{results['sharpe_ratio'] if results['sharpe_ratio'] else 'N/A'}</div>
        </div>
        <div class="metric">
            <div class="metric-label">Max Drawdown</div>
            <div class="metric-value">{results['max_drawdown']:.2f}%</div>
        </div>
        <div class="metric">
            <div class="metric-label">Win Ratio</div>
            <div class="metric-value">{results['win_ratio']:.2f}%</div>
        </div>
    </div>

    <div class="section">
        <h2>Trade Statistics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Starting Capital</td>
                <td>${results['start_value']:,.2f}</td>
            </tr>
            <tr>
                <td>Ending Capital</td>
                <td>${results['end_value']:,.2f}</td>
            </tr>
            <tr>
                <td>Total PnL</td>
                <td>${results['pnl']:,.2f}</td>
            </tr>
            <tr>
                <td>Total Trades</td>
                <td>{results['total_trades']}</td>
            </tr>
            <tr>
                <td>Winning Trades</td>
                <td>{results['won_trades']}</td>
            </tr>
            <tr>
                <td>Losing Trades</td>
                <td>{results['lost_trades']}</td>
            </tr>
        </table>
    </div>

    <div class="section">
        <h2>ML Model Performance</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Accuracy</td>
                <td>{model_metrics.get('accuracy', 'N/A')}</td>
            </tr>
            <tr>
                <td>Precision</td>
                <td>{model_metrics.get('precision', 'N/A')}</td>
            </tr>
            <tr>
                <td>Recall</td>
                <td>{model_metrics.get('recall', 'N/A')}</td>
            </tr>
            <tr>
                <td>F1 Score</td>
                <td>{model_metrics.get('f1', 'N/A')}</td>
            </tr>
        </table>
    </div>

</body>
</html>
"""

        with open(filename, 'w') as f:
            f.write(html_content)

    def create_performance_summary(self, all_results):
        """
        Create summary of all strategies.

        Args:
            all_results (list): List of result dictionaries

        Returns:
            pd.DataFrame: Summary dataframe
        """
        summary_data = []

        for result in all_results:
            if result is not None:
                summary_data.append({
                    'Ticker': result['ticker'],
                    'Total_Return_%': result['return_pct'],
                    'Sharpe_Ratio': result['sharpe_ratio'] if result['sharpe_ratio'] else 0.0,
                    'Max_Drawdown_%': result['max_drawdown'],
                    'Win_Ratio_%': result['win_ratio'],
                    'Total_Trades': result['total_trades']
                })

        return pd.DataFrame(summary_data)

    def save_summary_to_csv(self, summary_df, filename):
        """
        Save summary to CSV.

        Args:
            summary_df (pd.DataFrame): Summary dataframe
            filename (str): Output filename
        """
        summary_df.to_csv(filename, index=False)


# ==============================================================================
# SECTION 4: STRATEGY ANALYZER
# ==============================================================================

class StrategyAnalyzer:
    """
    Analyzes and compares multiple trading strategies.
    """

    def __init__(self):
        """Initialize the strategy analyzer."""
        self.strategies_results = []

    def add_strategy_result(self, result):
        """
        Add a strategy result to the analyzer.

        Args:
            result (dict): Strategy result dictionary
        """
        if result is not None:
            self.strategies_results.append(result)

    def rank_by_sharpe(self, n=10):
        """
        Rank strategies by Sharpe ratio.

        Args:
            n (int): Number of top strategies to return

        Returns:
            pd.DataFrame: Top n strategies by Sharpe ratio
        """
        df = pd.DataFrame(self.strategies_results)

        # Handle None values in sharpe_ratio
        df['sharpe_ratio'] = df['sharpe_ratio'].fillna(0.0)

        # Sort by Sharpe ratio
        df_sorted = df.sort_values('sharpe_ratio', ascending=False)

        return df_sorted.head(n)

    def rank_by_drawdown(self, n=10):
        """
        Rank strategies by maximum drawdown (lower is better).

        Args:
            n (int): Number of top strategies to return

        Returns:
            pd.DataFrame: Top n strategies by drawdown
        """
        df = pd.DataFrame(self.strategies_results)

        # Sort by max drawdown (ascending - lower drawdown is better)
        df_sorted = df.sort_values('max_drawdown', ascending=True)

        return df_sorted.head(n)

    def get_all_results_df(self, filename=None):
        """
        Get all results as DataFrame and optionally save to CSV.

        Args:
            filename (str): Output filename

        Returns:
            pd.DataFrame: All strategies dataframe
        """
        df = pd.DataFrame(self.strategies_results)

        if filename:
            df.to_csv(filename, index=False)

        return df

# ==============================================================================
# END OF MODULE 3 (FIXED VERSION)
# ==============================================================================