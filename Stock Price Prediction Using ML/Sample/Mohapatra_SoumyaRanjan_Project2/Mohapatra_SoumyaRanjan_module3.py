"""
Module 3: BackTrader Strategy, Backtesting, and Reporting
Contains: MLStrategy, BacktestRunner, ReportGenerator, StrategyAnalyzer
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

try:
    import backtrader as bt
    import quantstats as qs
except ImportError:
    pass


class MLStrategy(bt.Strategy):
    """ML-based trading strategy."""

    params = (
        ('stake', 0.95),
        ('printlog', False),
    )

    def __init__(self):
        self.dataclose = self.datas[0].close
        self.order = None
        self.buyprice = None
        self.buycomm = None
        self.signal = None
        self.trade_results = []

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status in [order.Completed]:
            if order.isbuy():
                self.buyprice = order.executed.price
                self.buycomm = order.executed.comm
        self.order = None

    def notify_trade(self, trade):
        if not trade.isclosed:
            return
        self.trade_results.append({
            'pnl': trade.pnl,
            'pnlcomm': trade.pnlcomm
        })

    def next(self):
        if self.order:
            return

        signal = self.datas[0].signal[0] if hasattr(self.datas[0], 'signal') else None

        if signal is None:
            return

        if not self.position:
            if signal == 1:
                size = int((self.broker.getcash() * self.params.stake) / self.dataclose[0])
                if size > 0:
                    self.order = self.buy(size=size)
        else:
            if signal == 0:
                self.order = self.sell(size=self.position.size)


class SignalData(bt.feeds.PandasData):
    """Custom data feed with ML signals."""

    lines = ('signal', 'probability',)

    params = (
        ('signal', -1),
        ('probability', -1),
    )


class BacktestRunner:
    """Runs backtests using BackTrader."""

    def __init__(self, initial_cash=100000.0, commission=0.001):
        self.initial_cash = initial_cash
        self.commission = commission
        self.results = {}

    def prepare_data_with_signals(self, df, predictions, probabilities=None):
        """Prepare dataframe with ML signals."""
        df_backtest = df.copy()

        if 'Date' in df_backtest.columns:
            df_backtest['Date'] = pd.to_datetime(df_backtest['Date'])
            df_backtest.set_index('Date', inplace=True)

        df_backtest['signal'] = 0

        if len(predictions) > 0:
            test_indices = df_backtest.index[-len(predictions):]
            df_backtest.loc[test_indices, 'signal'] = predictions

        if probabilities is not None:
            df_backtest['probability'] = 0.5
            if len(probabilities) > 0:
                test_indices = df_backtest.index[-len(probabilities):]
                df_backtest.loc[test_indices, 'probability'] = probabilities
        else:
            df_backtest['probability'] = 0.5

        return df_backtest

    def run_backtest(self, df_with_signals, strategy=MLStrategy):
        """Run backtest."""
        cerebro = bt.Cerebro()
        cerebro.addstrategy(strategy)

        data = SignalData(
            dataname=df_with_signals,
            datetime=None,
            open='Open',
            high='High',
            low='Low',
            close='Close',
            volume='Volume',
            openinterest=-1,
            signal='signal',
            probability='probability'
        )

        cerebro.adddata(data)
        cerebro.broker.setcash(self.initial_cash)
        cerebro.broker.setcommission(commission=self.commission)

        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe',
                          riskfreerate=0.02, annualize=True)
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
        cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
        cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='timereturn')

        results = cerebro.run()
        strat = results[0]

        final_value = cerebro.broker.getvalue()
        total_return = (final_value - self.initial_cash) / self.initial_cash * 100

        sharpe_dict = strat.analyzers.sharpe.get_analysis()
        drawdown_dict = strat.analyzers.drawdown.get_analysis()
        trades_dict = strat.analyzers.trades.get_analysis()
        timereturn_dict = strat.analyzers.timereturn.get_analysis()

        sharpe_ratio = sharpe_dict.get('sharperatio', 0) if sharpe_dict.get('sharperatio') else 0
        max_drawdown = drawdown_dict.get('max', {}).get('drawdown', 0)

        total_trades = trades_dict.get('total', {}).get('total', 0)
        won_trades = trades_dict.get('won', {}).get('total', 0)
        lost_trades = trades_dict.get('lost', {}).get('total', 0)
        win_rate = (won_trades / total_trades * 100) if total_trades > 0 else 0

        returns_series = pd.Series(timereturn_dict)
        returns_series.index = pd.to_datetime(returns_series.index)

        return {
            'initial_value': self.initial_cash,
            'final_value': final_value,
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': total_trades,
            'won_trades': won_trades,
            'lost_trades': lost_trades,
            'win_rate': win_rate,
            'returns_series': returns_series
        }


class ReportGenerator:
    """Generates trading reports."""

    def __init__(self, output_dir='reports'):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def generate_html_report(self, returns_series, ticker, model_name):
        """Generate HTML report using quantstats."""
        try:
            filename = '{}_{}_report.html'.format(ticker, model_name)
            filepath = os.path.join(self.output_dir, filename)

            qs.reports.html(
                returns_series,
                output=filepath,
                title='{} - {} Strategy'.format(ticker, model_name)
            )

            return filepath
        except:
            return None

    def generate_summary_report(self, results_dict, output_file='backtest_summary.csv'):
        """Generate summary CSV."""
        summary_data = []

        for ticker, models in results_dict.items():
            for model_name, results in models.items():
                summary_data.append({
                    'Ticker': ticker,
                    'Model': model_name,
                    'Initial_Value': results['initial_value'],
                    'Final_Value': results['final_value'],
                    'Total_Return_%': results['total_return'],
                    'Sharpe_Ratio': results['sharpe_ratio'],
                    'Max_Drawdown_%': results['max_drawdown'],
                    'Total_Trades': results['total_trades'],
                    'Win_Rate_%': results['win_rate']
                })

        summary_df = pd.DataFrame(summary_data)
        output_path = os.path.join(self.output_dir, output_file)
        summary_df.to_csv(output_path, index=False)

        return output_path


class StrategyAnalyzer:
    """Analyzes and compares strategies."""

    def __init__(self):
        self.results = {}

    def add_result(self, ticker, model_name, backtest_result):
        if ticker not in self.results:
            self.results[ticker] = {}
        self.results[ticker][model_name] = backtest_result

    def rank_by_sharpe(self, top_n=10):
        all_results = []
        for ticker, models in self.results.items():
            for model_name, result in models.items():
                all_results.append({
                    'Ticker': ticker,
                    'Model': model_name,
                    'Sharpe_Ratio': result['sharpe_ratio'],
                    'Total_Return': result['total_return'],
                    'Max_Drawdown': result['max_drawdown']
                })
        ranked_df = pd.DataFrame(all_results)
        return ranked_df.sort_values('Sharpe_Ratio', ascending=False).head(top_n)

    def rank_by_return(self, top_n=10):
        all_results = []
        for ticker, models in self.results.items():
            for model_name, result in models.items():
                all_results.append({
                    'Ticker': ticker,
                    'Model': model_name,
                    'Total_Return': result['total_return'],
                    'Sharpe_Ratio': result['sharpe_ratio'],
                    'Max_Drawdown': result['max_drawdown']
                })
        ranked_df = pd.DataFrame(all_results)
        return ranked_df.sort_values('Total_Return', ascending=False).head(top_n)

    def rank_by_drawdown(self, top_n=10):
        all_results = []
        for ticker, models in self.results.items():
            for model_name, result in models.items():
                all_results.append({
                    'Ticker': ticker,
                    'Model': model_name,
                    'Max_Drawdown': result['max_drawdown'],
                    'Total_Return': result['total_return'],
                    'Sharpe_Ratio': result['sharpe_ratio']
                })
        ranked_df = pd.DataFrame(all_results)
        return ranked_df.sort_values('Max_Drawdown', ascending=True).head(top_n)