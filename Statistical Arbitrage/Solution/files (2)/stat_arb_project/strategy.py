"""
Statistical Arbitrage Strategy Orchestrator
Main class that coordinates all components to run the complete strategy.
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


class StatArbStrategy:
    """
    Main orchestrator for the Statistical Arbitrage Strategy.
    
    This class coordinates:
    1. Data loading and preprocessing
    2. PCA factor model estimation
    3. S-score calculation
    4. Signal generation
    5. Portfolio management
    6. Performance tracking
    """
    
    def __init__(self,
                 prices_path: str,
                 universe_path: str,
                 window_size: int = 240,
                 n_factors: int = 2,
                 min_valid_ratio: float = 0.8,
                 trade_params: TradeParameters = None):
        """
        Initialize the strategy.
        
        Args:
            prices_path: Path to price data CSV
            universe_path: Path to universe definition CSV
            window_size: Size of estimation window (in hours)
            n_factors: Number of PCA factors
            min_valid_ratio: Minimum ratio of valid data required
            trade_params: Trading parameters
        """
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
        
        # Storage for results
        self.eigenvector_history_1 = {}  # First eigenvector at each timestamp
        self.eigenvector_history_2 = {}  # Second eigenvector at each timestamp
        self.s_score_history = {}  # S-scores for all tokens at each timestamp
        self.factor_returns_history = {}  # Factor returns at each timestamp
        
    def _get_estimation_window(self, 
                               current_time: pd.Timestamp) -> Tuple[pd.Timestamp, pd.Timestamp]:
        """Get the start and end times for the estimation window."""
        end_time = current_time - pd.Timedelta(hours=1)  # Exclude current hour
        start_time = end_time - pd.Timedelta(hours=self.window_size)
        return start_time, end_time
    
    def _estimate_factors_at_time(self,
                                  current_time: pd.Timestamp,
                                  universe: List[str]) -> Optional[FactorModelResult]:
        """
        Estimate PCA factors at a specific time.
        
        Args:
            current_time: Current timestamp
            universe: List of tokens in current universe
            
        Returns:
            FactorModelResult or None if estimation fails
        """
        start_time, end_time = self._get_estimation_window(current_time)
        
        # Get valid tokens and their prices
        try:
            tokens, prices = self.data_loader.get_common_tokens_with_valid_data(
                universe, start_time, end_time, self.min_valid_ratio
            )
        except Exception as e:
            return None
        
        if len(tokens) < self.n_factors + 1:
            return None
        
        # Calculate returns
        returns = self.data_loader.get_returns(prices)
        
        if len(returns) < 10:
            return None
        
        # Fit PCA model
        try:
            pca_model = PCAFactorModel(n_factors=self.n_factors)
            result = pca_model.fit(returns)
            return result
        except Exception as e:
            return None
    
    def _calculate_s_scores_at_time(self,
                                    current_time: pd.Timestamp,
                                    universe: List[str],
                                    pca_result: FactorModelResult) -> Dict[str, Optional[float]]:
        """
        Calculate s-scores for all tokens at a specific time.
        
        Args:
            current_time: Current timestamp
            universe: List of tokens in current universe
            pca_result: PCA factor model results
            
        Returns:
            Dictionary mapping tokens to s-scores
        """
        start_time, end_time = self._get_estimation_window(current_time)
        
        # Get returns for the estimation window
        tokens, prices = self.data_loader.get_common_tokens_with_valid_data(
            universe, start_time, end_time, self.min_valid_ratio
        )
        returns = self.data_loader.get_returns(prices)
        
        # Calculate s-scores
        s_results = self.s_score_calc.calculate_s_scores(
            returns, pca_result.factor_returns, tokens, center_means=True
        )
        
        # Extract just the s-scores
        s_scores = {}
        for token in universe:
            if token in s_results and s_results[token] is not None:
                s_scores[token] = s_results[token].s_score
            else:
                s_scores[token] = None
        
        return s_scores
    
    def run_backtest(self,
                     start_time: str,
                     end_time: str,
                     verbose: bool = True,
                     update_frequency: int = 24) -> Dict:
        """
        Run the complete backtest over a time period.
        
        Args:
            start_time: Start datetime string
            end_time: End datetime string
            verbose: Whether to show progress bar
            update_frequency: How often to update PCA (in hours). Default 24 = daily.
            
        Returns:
            Dictionary containing all results
        """
        # Reset portfolio
        self.portfolio_manager.reset()
        
        # Get all timestamps in the test period
        timestamps = self.data_loader.get_test_period_timestamps(start_time, end_time)
        
        if verbose:
            print(f"Running backtest from {start_time} to {end_time}")
            print(f"Total periods: {len(timestamps)}")
            print(f"PCA update frequency: every {update_frequency} hours")
        
        iterator = tqdm(timestamps, desc="Backtesting") if verbose else timestamps
        
        prev_prices = None
        cached_pca_result = None
        cached_s_scores = None
        last_pca_update = None
        
        for idx, t in enumerate(iterator):
            try:
                # Get current universe
                universe = self.data_loader.get_universe_at_time(t)
                
                # Only update PCA every update_frequency hours
                should_update_pca = (last_pca_update is None or 
                                     idx % update_frequency == 0)
                
                if should_update_pca:
                    # Estimate PCA factors
                    pca_result = self._estimate_factors_at_time(t, universe)
                    
                    if pca_result is not None:
                        cached_pca_result = pca_result
                        last_pca_update = t
                        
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
                        cached_s_scores = self._calculate_s_scores_at_time(t, universe, pca_result)
                        self.s_score_history[t] = cached_s_scores
                
                if cached_pca_result is None or cached_s_scores is None:
                    continue
                
                # Use cached s-scores for signal generation
                s_scores = cached_s_scores
                
                # Generate signals
                positions = self.portfolio_manager.get_all_positions()
                signals = self.signal_generator.generate_signals_for_universe(s_scores, positions)
                
                # Record signals
                self.signal_recorder.record(t, signals)
                
                # Get current prices
                current_prices = self.data_loader.get_prices_for_tokens(
                    universe, t, t
                )
                if len(current_prices) == 0:
                    continue
                current_prices = current_prices.iloc[0]
                
                # Calculate returns if we have previous prices
                if prev_prices is not None:
                    returns = {}
                    for token in universe:
                        if token in current_prices and token in prev_prices:
                            if prev_prices[token] > 0 and not np.isnan(current_prices[token]):
                                returns[token] = (current_prices[token] / prev_prices[token]) - 1
                            else:
                                returns[token] = np.nan
                        else:
                            returns[token] = np.nan
                    
                    # Calculate portfolio return
                    portfolio_return = self.portfolio_manager.calculate_portfolio_return(returns)
                    self.portfolio_manager.update_equity(portfolio_return, t)
                
                # Execute signals
                for token, signal in signals.items():
                    if token in current_prices and not np.isnan(current_prices[token]):
                        self.portfolio_manager.execute_signal(
                            token, signal, current_prices[token], t
                        )
                
                prev_prices = current_prices
                
            except Exception as e:
                if verbose:
                    print(f"Error at {t}: {e}")
                continue
        
        # Calculate performance metrics
        returns = np.array(self.portfolio_manager.returns_history)
        equity = self.portfolio_manager.get_equity_series()
        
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
        """
        Get eigenvector history as DataFrame.
        
        Args:
            factor: Which factor (1 or 2)
            
        Returns:
            DataFrame with timestamps as rows, tokens as columns
        """
        if factor == 1:
            history = self.eigenvector_history_1
        else:
            history = self.eigenvector_history_2
        
        return pd.DataFrame(history).T
    
    def get_s_score_for_token(self, token: str) -> pd.Series:
        """
        Get s-score history for a specific token.
        
        Args:
            token: Token symbol
            
        Returns:
            Series of s-scores over time
        """
        s_scores = {}
        for t, scores in self.s_score_history.items():
            if token in scores:
                s_scores[t] = scores[token]
        
        return pd.Series(s_scores, name=f'{token}_s_score')
    
    def save_eigenvector_csv(self, filepath: str, factor: int = 1) -> None:
        """Save eigenvector history to CSV."""
        df = self.get_eigenvector_df(factor)
        df.to_csv(filepath)
        print(f"Saved eigenvector {factor} to {filepath}")
    
    def save_signals_csv(self, filepath: str) -> None:
        """Save trading signals to CSV."""
        self.signal_recorder.save_to_csv(filepath)
        print(f"Saved signals to {filepath}")
    
    def calculate_eigenportfolio_cumulative_returns(self,
                                                    start_time: str,
                                                    end_time: str) -> pd.DataFrame:
        """
        Calculate cumulative returns for eigenportfolios over test period.
        """
        timestamps = self.data_loader.get_test_period_timestamps(start_time, end_time)
        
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
        
        for i, t in enumerate(timestamps):
            if t not in self.eigenvector_history_1:
                continue
            
            # Get current prices
            universe = self.data_loader.get_universe_at_time(t)
            prices = self.data_loader.get_prices_for_tokens(list(set(universe + ['BTC', 'ETH'])), t, t)
            
            if len(prices) == 0:
                continue
            
            current_prices = prices.iloc[0].to_dict()
            
            if prev_prices is not None:
                # Calculate eigenportfolio returns
                ev1 = self.eigenvector_history_1[t]
                ev2 = self.eigenvector_history_2[t]
                
                # Normalize weights
                weights1 = ev1 / np.abs(ev1).sum()
                weights2 = ev2 / np.abs(ev2).sum()
                
                ret1 = 0.0
                ret2 = 0.0
                
                for token in ev1.index:
                    if token in current_prices and token in prev_prices:
                        curr_price = current_prices.get(token, 0)
                        prev_price = prev_prices.get(token, 0)
                        if prev_price > 0 and curr_price > 0:
                            token_ret = (curr_price / prev_price) - 1
                            ret1 += weights1[token] * token_ret
                            ret2 += weights2[token] * token_ret
                
                cum_ret_1 *= (1 + ret1)
                cum_ret_2 *= (1 + ret2)
                
                # BTC and ETH returns
                btc_curr = current_prices.get('BTC', 0)
                btc_prev = prev_prices.get('BTC', 0)
                if btc_prev > 0 and btc_curr > 0:
                    btc_cum *= (1 + (btc_curr / btc_prev - 1))
                
                eth_curr = current_prices.get('ETH', 0)
                eth_prev = prev_prices.get('ETH', 0)
                if eth_prev > 0 and eth_curr > 0:
                    eth_cum *= (1 + (eth_curr / eth_prev - 1))
            
            cumulative_returns['Eigenportfolio_1'].append(cum_ret_1 - 1)
            cumulative_returns['Eigenportfolio_2'].append(cum_ret_2 - 1)
            cumulative_returns['BTC'].append(btc_cum - 1)
            cumulative_returns['ETH'].append(eth_cum - 1)
            cumulative_returns['timestamp'].append(t)
            
            prev_prices = current_prices
        
        df = pd.DataFrame(cumulative_returns)
        df.set_index('timestamp', inplace=True)
        return df


if __name__ == "__main__":
    # Quick test
    strategy = StatArbStrategy(
        prices_path="/mnt/user-data/uploads/1765084578463_coin_all_prices_full.csv",
        universe_path="/mnt/user-data/uploads/1765084578463_coin_universe_150K_40.csv"
    )
    
    # Run a short backtest
    results = strategy.run_backtest(
        start_time="2021-09-26T00:00:00",
        end_time="2021-09-30T23:00:00",
        verbose=True
    )
