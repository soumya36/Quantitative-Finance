"""
Optimized Statistical Arbitrage Strategy
Faster implementation with caching and reduced overhead.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from data_loader import DataLoader
from pca_factor_model import PCAFactorModel, FactorModelResult
from ou_model import SScoreCalculator, OUParameters
from trading_signals import (
    SignalGenerator, PortfolioManager, PerformanceMetrics,
    SignalRecorder, TradeParameters, Signal, Position
)


class OptimizedStatArbStrategy:
    """
    Optimized version of the Statistical Arbitrage Strategy.
    Uses vectorized operations and caching for faster execution.
    """
    
    def __init__(self,
                 prices_path: str,
                 universe_path: str,
                 window_size: int = 240,
                 n_factors: int = 2,
                 min_valid_ratio: float = 0.8,
                 trade_params: TradeParameters = None):
        """Initialize the strategy."""
        self.window_size = window_size
        self.n_factors = n_factors
        self.min_valid_ratio = min_valid_ratio
        self.trade_params = trade_params or TradeParameters()
        
        # Initialize components
        print("Loading data...")
        self.data_loader = DataLoader(prices_path, universe_path)
        self.s_score_calc = SScoreCalculator()
        self.signal_generator = SignalGenerator(self.trade_params)
        self.portfolio_manager = PortfolioManager()
        self.signal_recorder = SignalRecorder()
        
        # Pre-compute all returns
        print("Pre-computing returns...")
        self.all_returns = self.data_loader.prices_df.pct_change()
        
        # Storage for results
        self.eigenvector_history_1 = {}
        self.eigenvector_history_2 = {}
        self.s_score_history = {}
        
    def _get_window_returns(self, end_idx: int, tokens: List[str]) -> pd.DataFrame:
        """Get returns for a window ending at end_idx."""
        start_idx = max(0, end_idx - self.window_size)
        valid_tokens = [t for t in tokens if t in self.all_returns.columns]
        return self.all_returns.iloc[start_idx:end_idx][valid_tokens].copy()
    
    def _estimate_factors_fast(self, returns: pd.DataFrame) -> Optional[FactorModelResult]:
        """Fast factor estimation."""
        # Remove columns with too many NaNs
        valid_ratio = returns.notna().sum() / len(returns)
        valid_cols = valid_ratio[valid_ratio >= self.min_valid_ratio].index.tolist()
        
        if len(valid_cols) < self.n_factors + 1:
            return None
        
        returns_clean = returns[valid_cols].fillna(0)
        
        try:
            pca_model = PCAFactorModel(n_factors=self.n_factors)
            return pca_model.fit(returns_clean)
        except:
            return None
    
    def run_backtest(self,
                     start_time: str,
                     end_time: str,
                     verbose: bool = True,
                     sample_rate: int = 1) -> Dict:
        """
        Run backtest with optional sampling for speed.
        
        Args:
            start_time: Start datetime
            end_time: End datetime
            verbose: Show progress
            sample_rate: Sample every N periods (1 = all periods)
        """
        self.portfolio_manager.reset()
        
        timestamps = self.data_loader.get_test_period_timestamps(start_time, end_time)
        
        # Optional sampling for faster execution
        if sample_rate > 1:
            timestamps = timestamps[::sample_rate]
        
        if verbose:
            print(f"Running backtest from {start_time} to {end_time}")
            print(f"Total periods: {len(timestamps)}")
        
        iterator = tqdm(timestamps, desc="Backtesting") if verbose else timestamps
        
        prev_prices = None
        
        for t in iterator:
            try:
                # Get timestamp index in the full data
                t_idx = self.data_loader.prices_df.index.get_loc(t)
                
                if t_idx < self.window_size:
                    continue
                
                # Get current universe
                universe = self.data_loader.get_universe_at_time(t)
                
                # Get window returns
                window_returns = self._get_window_returns(t_idx, universe)
                
                if len(window_returns) < 50:
                    continue
                
                # Estimate factors
                pca_result = self._estimate_factors_fast(window_returns)
                
                if pca_result is None:
                    continue
                
                # Store eigenvector history
                self.eigenvector_history_1[t] = pd.Series(
                    pca_result.eigenvectors[0, :],
                    index=pca_result.token_list
                )
                self.eigenvector_history_2[t] = pd.Series(
                    pca_result.eigenvectors[1, :],
                    index=pca_result.token_list
                )
                
                # Calculate s-scores
                valid_tokens = pca_result.token_list
                s_results = self.s_score_calc.calculate_s_scores(
                    window_returns[valid_tokens],
                    pca_result.factor_returns,
                    valid_tokens,
                    center_means=True
                )
                
                s_scores = {}
                for token in universe:
                    if token in s_results and s_results[token] is not None:
                        s_scores[token] = s_results[token].s_score
                    else:
                        s_scores[token] = None
                
                self.s_score_history[t] = s_scores
                
                # Generate signals
                positions = self.portfolio_manager.get_all_positions()
                signals = self.signal_generator.generate_signals_for_universe(s_scores, positions)
                
                # Record signals
                self.signal_recorder.record(t, signals)
                
                # Get current prices
                current_prices = self.data_loader.prices_df.loc[t, universe].to_dict()
                
                # Calculate returns if we have previous prices
                if prev_prices is not None:
                    returns = {}
                    for token in universe:
                        if token in current_prices and token in prev_prices:
                            p_curr = current_prices.get(token, np.nan)
                            p_prev = prev_prices.get(token, np.nan)
                            if p_prev > 0 and not np.isnan(p_curr):
                                returns[token] = (p_curr / p_prev) - 1
                            else:
                                returns[token] = np.nan
                        else:
                            returns[token] = np.nan
                    
                    portfolio_return = self.portfolio_manager.calculate_portfolio_return(returns)
                    self.portfolio_manager.update_equity(portfolio_return, t)
                
                # Execute signals
                for token, signal in signals.items():
                    price = current_prices.get(token, np.nan)
                    if not np.isnan(price):
                        self.portfolio_manager.execute_signal(token, signal, price, t)
                
                prev_prices = current_prices
                
            except Exception as e:
                continue
        
        # Calculate performance metrics
        returns = np.array(self.portfolio_manager.returns_history)
        equity = self.portfolio_manager.get_equity_series()
        
        if len(equity) == 0:
            return {'error': 'No trades executed'}
        
        sharpe = PerformanceMetrics.calculate_sharpe_ratio(returns)
        max_dd, peak, trough = PerformanceMetrics.calculate_max_drawdown(equity)
        cum_return = PerformanceMetrics.calculate_cumulative_return(equity)
        volatility = PerformanceMetrics.calculate_volatility(returns)
        
        results = {
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd,
            'cumulative_return': cum_return,
            'volatility': volatility,
            'equity_series': equity,
            'returns_series': self.portfolio_manager.get_returns_series(),
            'num_trades': len(self.portfolio_manager.trade_log),
            'peak_date': peak,
            'trough_date': trough
        }
        
        if verbose:
            print(f"\n=== Performance Summary ===")
            print(f"Sharpe Ratio: {sharpe:.4f}")
            print(f"Maximum Drawdown: {max_dd*100:.2f}%")
            print(f"Cumulative Return: {cum_return*100:.2f}%")
            print(f"Annualized Volatility: {volatility*100:.2f}%")
            print(f"Number of Trades: {results['num_trades']}")
        
        return results
    
    def get_eigenvector_df(self, factor: int = 1) -> pd.DataFrame:
        """Get eigenvector history as DataFrame."""
        if factor == 1:
            history = self.eigenvector_history_1
        else:
            history = self.eigenvector_history_2
        return pd.DataFrame(history).T
    
    def get_s_score_for_token(self, token: str) -> pd.Series:
        """Get s-score history for a specific token."""
        s_scores = {}
        for t, scores in self.s_score_history.items():
            if token in scores:
                s_scores[t] = scores[token]
        return pd.Series(s_scores, name=f'{token}_s_score')
    
    def save_signals_csv(self, filepath: str) -> None:
        """Save trading signals to CSV."""
        self.signal_recorder.save_to_csv(filepath)
        print(f"Saved signals to {filepath}")
    
    def calculate_eigenportfolio_cumulative_returns(self,
                                                    start_time: str,
                                                    end_time: str) -> pd.DataFrame:
        """Calculate cumulative returns for eigenportfolios."""
        if not self.eigenvector_history_1:
            return pd.DataFrame()
        
        cumulative_returns = {
            'Eigenportfolio_1': [],
            'Eigenportfolio_2': [],
            'BTC': [],
            'ETH': [],
            'timestamp': []
        }
        
        cum_ret_1 = 1.0
        cum_ret_2 = 1.0
        btc_cum = 1.0
        eth_cum = 1.0
        
        prev_prices = None
        
        sorted_times = sorted(self.eigenvector_history_1.keys())
        
        for t in sorted_times:
            try:
                current_prices = self.data_loader.prices_df.loc[t].to_dict()
                
                if prev_prices is not None:
                    ev1 = self.eigenvector_history_1[t]
                    ev2 = self.eigenvector_history_2[t]
                    
                    weights1 = ev1 / np.abs(ev1).sum()
                    weights2 = ev2 / np.abs(ev2).sum()
                    
                    ret1 = 0.0
                    ret2 = 0.0
                    
                    for token in ev1.index:
                        if token in current_prices and token in prev_prices:
                            p_curr = current_prices.get(token, np.nan)
                            p_prev = prev_prices.get(token, np.nan)
                            if p_prev > 0 and p_curr > 0:
                                token_ret = (p_curr / p_prev) - 1
                                ret1 += weights1[token] * token_ret
                                ret2 += weights2[token] * token_ret
                    
                    cum_ret_1 *= (1 + ret1)
                    cum_ret_2 *= (1 + ret2)
                    
                    # BTC and ETH
                    if 'BTC' in current_prices and 'BTC' in prev_prices:
                        p_curr = current_prices.get('BTC', np.nan)
                        p_prev = prev_prices.get('BTC', np.nan)
                        if p_prev > 0 and p_curr > 0:
                            btc_cum *= (1 + (p_curr / p_prev - 1))
                    
                    if 'ETH' in current_prices and 'ETH' in prev_prices:
                        p_curr = current_prices.get('ETH', np.nan)
                        p_prev = prev_prices.get('ETH', np.nan)
                        if p_prev > 0 and p_curr > 0:
                            eth_cum *= (1 + (p_curr / p_prev - 1))
                
                cumulative_returns['Eigenportfolio_1'].append(cum_ret_1 - 1)
                cumulative_returns['Eigenportfolio_2'].append(cum_ret_2 - 1)
                cumulative_returns['BTC'].append(btc_cum - 1)
                cumulative_returns['ETH'].append(eth_cum - 1)
                cumulative_returns['timestamp'].append(t)
                
                prev_prices = current_prices
                
            except Exception as e:
                continue
        
        df = pd.DataFrame(cumulative_returns)
        df.set_index('timestamp', inplace=True)
        return df
