"""
Trading Signal Generator and Strategy Executor
Implements the signal generation and portfolio management for statistical arbitrage.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


class Signal(Enum):
    """Trading signal types."""
    BUY_TO_OPEN = 1      # Open long position
    SELL_TO_OPEN = -1    # Open short position
    CLOSE_LONG = 2       # Close long position
    CLOSE_SHORT = -2     # Close short position
    HOLD = 0             # No action


class Position(Enum):
    """Position states."""
    LONG = 1
    SHORT = -1
    FLAT = 0


@dataclass
class TradeParameters:
    """Trading parameters for signal generation."""
    s_bo: float = 1.25   # s-score threshold for buy-to-open (go long)
    s_so: float = 1.25   # s-score threshold for sell-to-open (go short)
    s_bc: float = 0.75   # s-score threshold for closing short (buy-to-close)
    s_sc: float = 0.50   # s-score threshold for closing long (sell-to-close)


@dataclass
class PortfolioState:
    """Current state of the portfolio."""
    positions: Dict[str, Position] = field(default_factory=dict)
    entry_prices: Dict[str, float] = field(default_factory=dict)
    entry_times: Dict[str, pd.Timestamp] = field(default_factory=dict)
    cash: float = 0.0
    equity: float = 1000000.0  # Starting equity


class SignalGenerator:
    """
    Generates trading signals based on s-scores.
    
    Trading rules (from equation 16 in the paper):
        - Buy to open if s < -s_bo
        - Sell to open if s > +s_so  
        - Close short if s < +s_bc
        - Close long if s > -s_sc
    """
    
    def __init__(self, params: TradeParameters = None):
        """
        Initialize the signal generator.
        
        Args:
            params: Trading parameters (uses defaults if None)
        """
        self.params = params or TradeParameters()
    
    def generate_signal(self, 
                       s_score: Optional[float],
                       current_position: Position) -> Signal:
        """
        Generate a trading signal for a single token.
        
        Args:
            s_score: Current s-score for the token (None if invalid)
            current_position: Current position in the token
            
        Returns:
            Trading signal
        """
        if s_score is None:
            # If we can't calculate s-score, close any open position
            if current_position == Position.LONG:
                return Signal.CLOSE_LONG
            elif current_position == Position.SHORT:
                return Signal.CLOSE_SHORT
            return Signal.HOLD
        
        if current_position == Position.FLAT:
            # No position - check for entry signals
            if s_score < -self.params.s_bo:
                return Signal.BUY_TO_OPEN
            elif s_score > self.params.s_so:
                return Signal.SELL_TO_OPEN
            return Signal.HOLD
        
        elif current_position == Position.LONG:
            # Long position - check for exit
            if s_score > -self.params.s_sc:
                return Signal.CLOSE_LONG
            return Signal.HOLD
        
        elif current_position == Position.SHORT:
            # Short position - check for exit
            if s_score < self.params.s_bc:
                return Signal.CLOSE_SHORT
            return Signal.HOLD
        
        return Signal.HOLD
    
    def generate_signals_for_universe(self,
                                      s_scores: Dict[str, Optional[float]],
                                      positions: Dict[str, Position]) -> Dict[str, Signal]:
        """
        Generate signals for all tokens in the universe.
        
        Args:
            s_scores: Dictionary mapping tokens to s-scores
            positions: Dictionary mapping tokens to current positions
            
        Returns:
            Dictionary mapping tokens to signals
        """
        signals = {}
        for token, s_score in s_scores.items():
            current_pos = positions.get(token, Position.FLAT)
            signals[token] = self.generate_signal(s_score, current_pos)
        
        return signals


class PortfolioManager:
    """
    Manages portfolio positions and calculates returns.
    """
    
    def __init__(self, initial_equity: float = 1000000.0):
        """
        Initialize the portfolio manager.
        
        Args:
            initial_equity: Starting equity value
        """
        self.initial_equity = initial_equity
        self.state = PortfolioState(equity=initial_equity)
        self.equity_history = []
        self.returns_history = []
        self.trade_log = []
    
    def reset(self):
        """Reset the portfolio to initial state."""
        self.state = PortfolioState(equity=self.initial_equity)
        self.equity_history = []
        self.returns_history = []
        self.trade_log = []
    
    def get_position(self, token: str) -> Position:
        """Get current position for a token."""
        return self.state.positions.get(token, Position.FLAT)
    
    def get_all_positions(self) -> Dict[str, Position]:
        """Get all current positions."""
        return self.state.positions.copy()
    
    def execute_signal(self, 
                      token: str, 
                      signal: Signal,
                      price: float,
                      timestamp: pd.Timestamp) -> None:
        """
        Execute a trading signal.
        
        Args:
            token: Token symbol
            signal: Trading signal to execute
            price: Current price of the token
            timestamp: Current timestamp
        """
        if signal == Signal.HOLD:
            return
        
        if signal == Signal.BUY_TO_OPEN:
            self.state.positions[token] = Position.LONG
            self.state.entry_prices[token] = price
            self.state.entry_times[token] = timestamp
            self.trade_log.append({
                'timestamp': timestamp,
                'token': token,
                'action': 'BUY_TO_OPEN',
                'price': price
            })
        
        elif signal == Signal.SELL_TO_OPEN:
            self.state.positions[token] = Position.SHORT
            self.state.entry_prices[token] = price
            self.state.entry_times[token] = timestamp
            self.trade_log.append({
                'timestamp': timestamp,
                'token': token,
                'action': 'SELL_TO_OPEN',
                'price': price
            })
        
        elif signal in [Signal.CLOSE_LONG, Signal.CLOSE_SHORT]:
            if token in self.state.positions:
                del self.state.positions[token]
                if token in self.state.entry_prices:
                    del self.state.entry_prices[token]
                if token in self.state.entry_times:
                    del self.state.entry_times[token]
                self.trade_log.append({
                    'timestamp': timestamp,
                    'token': token,
                    'action': 'CLOSE',
                    'price': price
                })
    
    def calculate_portfolio_return(self,
                                   returns: Dict[str, float]) -> float:
        """
        Calculate portfolio return for current period.
        
        Args:
            returns: Dictionary mapping tokens to their returns
            
        Returns:
            Portfolio return for the period
        """
        portfolio_return = 0.0
        num_positions = len(self.state.positions)
        
        if num_positions == 0:
            return 0.0
        
        # Equal weight across all positions
        weight = 1.0 / num_positions
        
        for token, position in self.state.positions.items():
            if token in returns and not np.isnan(returns[token]):
                token_return = returns[token]
                if position == Position.LONG:
                    portfolio_return += weight * token_return
                elif position == Position.SHORT:
                    portfolio_return -= weight * token_return
        
        return portfolio_return
    
    def update_equity(self, portfolio_return: float, timestamp: pd.Timestamp) -> None:
        """
        Update portfolio equity based on return.
        
        Args:
            portfolio_return: Portfolio return for the period
            timestamp: Current timestamp
        """
        self.state.equity *= (1 + portfolio_return)
        self.equity_history.append({
            'timestamp': timestamp,
            'equity': self.state.equity,
            'return': portfolio_return
        })
        self.returns_history.append(portfolio_return)
    
    def get_equity_series(self) -> pd.Series:
        """Get equity history as a pandas Series."""
        if not self.equity_history:
            return pd.Series()
        df = pd.DataFrame(self.equity_history)
        return df.set_index('timestamp')['equity']
    
    def get_returns_series(self) -> pd.Series:
        """Get returns history as a pandas Series."""
        if not self.equity_history:
            return pd.Series()
        df = pd.DataFrame(self.equity_history)
        return df.set_index('timestamp')['return']


class PerformanceMetrics:
    """
    Calculates strategy performance metrics.
    """
    
    @staticmethod
    def calculate_sharpe_ratio(returns: np.ndarray, 
                               risk_free_rate: float = 0.0,
                               periods_per_year: int = 8760) -> float:
        """
        Calculate annualized Sharpe ratio.
        
        Args:
            returns: Array of periodic returns
            risk_free_rate: Annual risk-free rate (default 0)
            periods_per_year: Number of periods per year (8760 for hourly)
            
        Returns:
            Annualized Sharpe ratio
        """
        if len(returns) == 0:
            return 0.0
        
        returns = np.array(returns)
        returns = returns[~np.isnan(returns)]
        
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0
        
        # Convert risk-free rate to periodic
        rf_periodic = risk_free_rate / periods_per_year
        
        excess_returns = returns - rf_periodic
        mean_excess = np.mean(excess_returns)
        std_returns = np.std(returns, ddof=1)
        
        # Annualize
        sharpe = (mean_excess / std_returns) * np.sqrt(periods_per_year)
        
        return sharpe
    
    @staticmethod
    def calculate_max_drawdown(equity_series: pd.Series) -> Tuple[float, pd.Timestamp, pd.Timestamp]:
        """
        Calculate maximum drawdown.
        
        Args:
            equity_series: Series of portfolio equity values
            
        Returns:
            Tuple of (max drawdown percentage, peak timestamp, trough timestamp)
        """
        if len(equity_series) == 0:
            return 0.0, None, None
        
        # Calculate running maximum
        rolling_max = equity_series.expanding().max()
        
        # Calculate drawdown
        drawdown = (equity_series - rolling_max) / rolling_max
        
        # Find maximum drawdown
        max_dd = drawdown.min()
        
        # Find peak and trough
        trough_idx = drawdown.idxmin()
        peak_idx = equity_series.loc[:trough_idx].idxmax()
        
        return abs(max_dd), peak_idx, trough_idx
    
    @staticmethod
    def calculate_cumulative_return(equity_series: pd.Series) -> float:
        """
        Calculate total cumulative return.
        
        Args:
            equity_series: Series of portfolio equity values
            
        Returns:
            Cumulative return as a decimal
        """
        if len(equity_series) < 2:
            return 0.0
        
        return (equity_series.iloc[-1] / equity_series.iloc[0]) - 1
    
    @staticmethod
    def calculate_volatility(returns: np.ndarray, 
                            periods_per_year: int = 8760) -> float:
        """
        Calculate annualized volatility.
        
        Args:
            returns: Array of periodic returns
            periods_per_year: Number of periods per year
            
        Returns:
            Annualized volatility
        """
        if len(returns) == 0:
            return 0.0
        
        returns = np.array(returns)
        returns = returns[~np.isnan(returns)]
        
        if len(returns) == 0:
            return 0.0
        
        return np.std(returns, ddof=1) * np.sqrt(periods_per_year)


class SignalRecorder:
    """
    Records trading signals for all tokens over time.
    """
    
    def __init__(self):
        """Initialize the signal recorder."""
        self.signals_history = []
    
    def record(self, timestamp: pd.Timestamp, signals: Dict[str, Signal]) -> None:
        """
        Record signals for a timestamp.
        
        Args:
            timestamp: Current timestamp
            signals: Dictionary mapping tokens to signals
        """
        record = {'timestamp': timestamp}
        for token, signal in signals.items():
            record[token] = signal.value
        self.signals_history.append(record)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert signal history to DataFrame."""
        if not self.signals_history:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.signals_history)
        df.set_index('timestamp', inplace=True)
        return df
    
    def save_to_csv(self, filepath: str) -> None:
        """Save signals to CSV file."""
        df = self.to_dataframe()
        df.to_csv(filepath)


if __name__ == "__main__":
    # Test the signal generator
    params = TradeParameters()
    generator = SignalGenerator(params)
    
    # Test various scenarios
    test_cases = [
        (None, Position.FLAT, Signal.HOLD),
        (-1.5, Position.FLAT, Signal.BUY_TO_OPEN),
        (1.5, Position.FLAT, Signal.SELL_TO_OPEN),
        (0.0, Position.FLAT, Signal.HOLD),
        (-0.3, Position.LONG, Signal.CLOSE_LONG),
        (0.5, Position.SHORT, Signal.CLOSE_SHORT),
        (-1.0, Position.LONG, Signal.HOLD),
        (1.0, Position.SHORT, Signal.HOLD),
    ]
    
    print("Signal Generation Tests:")
    for s_score, position, expected in test_cases:
        result = generator.generate_signal(s_score, position)
        status = "✓" if result == expected else "✗"
        print(f"{status} s={s_score}, pos={position.name} -> {result.name} (expected {expected.name})")
