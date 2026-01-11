"""
Data Loader Module for Statistical Arbitrage Strategy
Handles loading and preprocessing of crypto price data and universe definitions.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional


class DataLoader:
    """
    Handles loading and preprocessing of cryptocurrency price and universe data.
    
    Attributes:
        prices_df: DataFrame containing hourly prices for all tokens
        universe_df: DataFrame containing the top 40 tokens at each timestamp
    """
    
    def __init__(self, prices_path: str, universe_path: str):
        """
        Initialize the DataLoader with paths to data files.
        
        Args:
            prices_path: Path to the CSV file containing all token prices
            universe_path: Path to the CSV file containing the universe of top 40 tokens
        """
        self.prices_path = prices_path
        self.universe_path = universe_path
        self.prices_df = None
        self.universe_df = None
        self._load_data()
    
    def _load_data(self) -> None:
        """Load and preprocess the price and universe data."""
        # Load prices data
        self.prices_df = pd.read_csv(self.prices_path)
        self.prices_df['startTime'] = pd.to_datetime(self.prices_df['startTime'])
        self.prices_df.set_index('startTime', inplace=True)
        
        # Drop the 'time' column if it exists (it's just timestamp in ms)
        if 'time' in self.prices_df.columns:
            self.prices_df.drop(columns=['time'], inplace=True)
        
        # Replace 0 with NaN for missing prices
        self.prices_df.replace(0, np.nan, inplace=True)
        
        # Load universe data
        self.universe_df = pd.read_csv(self.universe_path)
        self.universe_df['startTime'] = pd.to_datetime(self.universe_df['startTime'])
        self.universe_df.set_index('startTime', inplace=True)
        
        # Drop the 'time' column if it exists
        if 'time' in self.universe_df.columns:
            self.universe_df.drop(columns=['time'], inplace=True)
        
        print(f"Loaded prices data: {self.prices_df.shape}")
        print(f"Loaded universe data: {self.universe_df.shape}")
        print(f"Date range: {self.prices_df.index.min()} to {self.prices_df.index.max()}")
    
    def get_universe_at_time(self, timestamp: pd.Timestamp) -> List[str]:
        """
        Get the list of top 40 tokens at a specific timestamp.
        
        Args:
            timestamp: The timestamp to query
            
        Returns:
            List of token symbols in the universe at that time
        """
        if timestamp not in self.universe_df.index:
            # Find the nearest timestamp
            idx = self.universe_df.index.get_indexer([timestamp], method='ffill')[0]
            if idx == -1:
                raise ValueError(f"No universe data available for {timestamp}")
            timestamp = self.universe_df.index[idx]
        
        row = self.universe_df.loc[timestamp]
        return [row[str(i)] for i in range(40)]
    
    def get_prices_for_tokens(self, tokens: List[str], 
                               start_time: pd.Timestamp, 
                               end_time: pd.Timestamp) -> pd.DataFrame:
        """
        Get price data for specified tokens within a time window.
        
        Args:
            tokens: List of token symbols
            start_time: Start of the time window
            end_time: End of the time window
            
        Returns:
            DataFrame with prices for the specified tokens
        """
        # Filter to valid tokens that exist in the price data
        valid_tokens = [t for t in tokens if t in self.prices_df.columns]
        
        mask = (self.prices_df.index >= start_time) & (self.prices_df.index <= end_time)
        return self.prices_df.loc[mask, valid_tokens].copy()
    
    def get_returns(self, prices_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate hourly returns from prices.
        
        Args:
            prices_df: DataFrame of prices
            
        Returns:
            DataFrame of hourly returns
        """
        returns = prices_df.pct_change()
        return returns.iloc[1:]  # Drop the first NaN row
    
    def get_common_tokens_with_valid_data(self, tokens: List[str],
                                           start_time: pd.Timestamp,
                                           end_time: pd.Timestamp,
                                           min_valid_ratio: float = 0.8) -> Tuple[List[str], pd.DataFrame]:
        """
        Get tokens that have at least min_valid_ratio of valid price data in the window.
        
        Args:
            tokens: List of candidate tokens
            start_time: Start of the time window
            end_time: End of the time window  
            min_valid_ratio: Minimum ratio of valid (non-NaN) prices required
            
        Returns:
            Tuple of (valid tokens list, prices DataFrame with forward-filled missing values)
        """
        prices = self.get_prices_for_tokens(tokens, start_time, end_time)
        
        # Calculate valid ratio for each token
        valid_ratios = prices.notna().sum() / len(prices)
        
        # Filter tokens with sufficient valid data
        valid_tokens = valid_ratios[valid_ratios >= min_valid_ratio].index.tolist()
        
        # Get prices for valid tokens and forward-fill missing values
        valid_prices = prices[valid_tokens].ffill()
        
        return valid_tokens, valid_prices
    
    def get_all_timestamps(self) -> pd.DatetimeIndex:
        """Get all available timestamps in the price data."""
        return self.prices_df.index
    
    def get_test_period_timestamps(self, start: str, end: str) -> pd.DatetimeIndex:
        """
        Get timestamps within a test period.
        
        Args:
            start: Start datetime string
            end: End datetime string
            
        Returns:
            DatetimeIndex of timestamps within the period
        """
        start_ts = pd.to_datetime(start)
        end_ts = pd.to_datetime(end)
        
        # Handle timezone awareness
        if self.prices_df.index.tz is not None:
            if start_ts.tz is None:
                start_ts = start_ts.tz_localize(self.prices_df.index.tz)
            if end_ts.tz is None:
                end_ts = end_ts.tz_localize(self.prices_df.index.tz)
        else:
            if start_ts.tz is not None:
                start_ts = start_ts.tz_localize(None)
            if end_ts.tz is not None:
                end_ts = end_ts.tz_localize(None)
        
        mask = (self.prices_df.index >= start_ts) & (self.prices_df.index <= end_ts)
        return self.prices_df.index[mask]


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader(
        prices_path="/mnt/user-data/uploads/1765084578463_coin_all_prices_full.csv",
        universe_path="/mnt/user-data/uploads/1765084578463_coin_universe_150K_40.csv"
    )
    
    # Test getting universe at a specific time
    test_time = pd.to_datetime("2021-09-26T12:00:00+00:00")
    universe = loader.get_universe_at_time(test_time)
    print(f"\nUniverse at {test_time}:")
    print(universe[:10], "...")
