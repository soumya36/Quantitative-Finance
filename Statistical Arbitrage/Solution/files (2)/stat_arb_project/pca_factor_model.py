"""
PCA Factor Model Module for Statistical Arbitrage Strategy
Implements Principal Component Analysis for extracting risk factors from crypto returns.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
from sklearn.decomposition import PCA
from dataclasses import dataclass


@dataclass
class FactorModelResult:
    """Container for factor model estimation results."""
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray  # Shape: (n_factors, n_tokens)
    eigenportfolio_weights: np.ndarray  # Shape: (n_factors, n_tokens)
    factor_returns: pd.DataFrame
    token_list: List[str]
    sigma_bars: np.ndarray  # Standard deviations of each token's returns


class PCAFactorModel:
    """
    Implements PCA-based factor model for extracting systematic risk factors.
    
    This class performs Principal Component Analysis on the correlation matrix
    of token returns to identify the main risk factors driving the crypto market.
    """
    
    def __init__(self, n_factors: int = 2):
        """
        Initialize the PCA Factor Model.
        
        Args:
            n_factors: Number of principal components to extract (default 2)
        """
        self.n_factors = n_factors
        self.pca = None
        self.result = None
    
    def fit(self, returns_df: pd.DataFrame) -> FactorModelResult:
        """
        Fit the PCA factor model to return data.
        
        Args:
            returns_df: DataFrame of token returns (rows=time, columns=tokens)
            
        Returns:
            FactorModelResult containing eigenvalues, eigenvectors, and factor returns
        """
        # Remove any rows with NaN values
        returns_clean = returns_df.dropna()
        
        if len(returns_clean) < 10:
            raise ValueError("Insufficient data for PCA analysis")
        
        token_list = returns_df.columns.tolist()
        n_tokens = len(token_list)
        
        # Calculate mean and standard deviation for each token
        means = returns_clean.mean()
        stds = returns_clean.std()
        
        # Avoid division by zero
        stds = stds.replace(0, np.nan)
        sigma_bars = stds.values
        
        # Standardize returns: Y_k = (R_k - R_bar) / sigma
        standardized_returns = (returns_clean - means) / stds
        standardized_returns = standardized_returns.dropna(axis=1)
        
        # Update token list and sigma_bars for valid tokens only
        valid_tokens = standardized_returns.columns.tolist()
        valid_indices = [token_list.index(t) for t in valid_tokens]
        sigma_bars = sigma_bars[valid_indices]
        token_list = valid_tokens
        n_tokens = len(token_list)
        
        if n_tokens < self.n_factors:
            raise ValueError(f"Need at least {self.n_factors} tokens, got {n_tokens}")
        
        # Compute empirical correlation matrix
        correlation_matrix = standardized_returns.corr().values
        
        # Perform eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(correlation_matrix)
        
        # Sort by eigenvalue in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Take top n_factors
        top_eigenvalues = eigenvalues[:self.n_factors]
        top_eigenvectors = eigenvectors[:, :self.n_factors].T  # Shape: (n_factors, n_tokens)
        
        # Calculate eigenportfolio weights: Q^(j)_i = v^(j)_i / sigma_bar_i
        eigenportfolio_weights = np.zeros_like(top_eigenvectors)
        for j in range(self.n_factors):
            eigenportfolio_weights[j, :] = top_eigenvectors[j, :] / sigma_bars
        
        # Calculate factor returns for all timestamps in original returns data
        # F_j,k = sum_i (v^(j)_i / sigma_bar_i) * R^i_k
        factor_returns_data = {}
        returns_for_calc = returns_df[token_list].copy()
        
        for j in range(self.n_factors):
            factor_returns_data[f'F{j+1}'] = returns_for_calc.apply(
                lambda row: np.nansum(eigenportfolio_weights[j, :] * row.values), axis=1
            )
        
        factor_returns = pd.DataFrame(factor_returns_data, index=returns_df.index)
        
        self.result = FactorModelResult(
            eigenvalues=top_eigenvalues,
            eigenvectors=top_eigenvectors,
            eigenportfolio_weights=eigenportfolio_weights,
            factor_returns=factor_returns,
            token_list=token_list,
            sigma_bars=sigma_bars
        )
        
        return self.result
    
    def get_eigenportfolio_weights_df(self, factor_index: int = 0) -> pd.Series:
        """
        Get eigenportfolio weights as a pandas Series.
        
        Args:
            factor_index: Which factor's weights to return (0 or 1)
            
        Returns:
            Series with token names as index and weights as values
        """
        if self.result is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        return pd.Series(
            self.result.eigenportfolio_weights[factor_index, :],
            index=self.result.token_list,
            name=f'Eigenportfolio_{factor_index + 1}_Weights'
        )
    
    def get_eigenvector_df(self, factor_index: int = 0) -> pd.Series:
        """
        Get eigenvector components as a pandas Series (for plotting).
        
        Args:
            factor_index: Which factor's eigenvector to return (0 or 1)
            
        Returns:
            Series with token names as index and eigenvector components as values
        """
        if self.result is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        return pd.Series(
            self.result.eigenvectors[factor_index, :],
            index=self.result.token_list,
            name=f'Eigenvector_{factor_index + 1}'
        )
    
    def calculate_cumulative_returns(self, prices_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate cumulative returns for eigenportfolios.
        
        Args:
            prices_df: DataFrame of prices for tokens in the model
            
        Returns:
            DataFrame with cumulative returns for each eigenportfolio
        """
        if self.result is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        # Get returns
        returns = prices_df.pct_change().dropna()
        
        # Filter to tokens in our model
        common_tokens = [t for t in self.result.token_list if t in returns.columns]
        returns = returns[common_tokens]
        
        # Get weights for common tokens
        token_indices = [self.result.token_list.index(t) for t in common_tokens]
        
        cumulative_returns = {}
        for j in range(self.n_factors):
            weights = self.result.eigenportfolio_weights[j, token_indices]
            # Normalize weights to sum to 1 for cumulative return calculation
            weights_normalized = weights / np.abs(weights).sum()
            
            portfolio_returns = returns.apply(
                lambda row: np.nansum(weights_normalized * row.values), axis=1
            )
            cumulative_returns[f'Eigenportfolio_{j+1}'] = (1 + portfolio_returns).cumprod() - 1
        
        return pd.DataFrame(cumulative_returns, index=returns.index)


class FactorModelManager:
    """
    Manages factor model estimation across multiple time periods.
    
    This class handles rolling estimation of the PCA factor model,
    storing results for each timestamp.
    """
    
    def __init__(self, n_factors: int = 2, window_size: int = 240):
        """
        Initialize the Factor Model Manager.
        
        Args:
            n_factors: Number of factors to extract
            window_size: Size of the rolling estimation window (in hours)
        """
        self.n_factors = n_factors
        self.window_size = window_size
        self.results_cache: Dict[pd.Timestamp, FactorModelResult] = {}
        self.eigenvector_history_1 = {}  # First eigenvector at each timestamp
        self.eigenvector_history_2 = {}  # Second eigenvector at each timestamp
    
    def estimate_at_time(self, returns_df: pd.DataFrame, 
                         timestamp: pd.Timestamp,
                         tokens: List[str]) -> FactorModelResult:
        """
        Estimate factor model at a specific timestamp using historical data.
        
        Args:
            returns_df: Full returns DataFrame
            timestamp: Current timestamp
            tokens: List of tokens in the current universe
            
        Returns:
            FactorModelResult for this timestamp
        """
        # Get the window of returns ending just before the current timestamp
        end_idx = returns_df.index.get_loc(timestamp)
        start_idx = max(0, end_idx - self.window_size)
        
        # Use returns from [start_idx, end_idx) - not including current timestamp
        window_returns = returns_df.iloc[start_idx:end_idx]
        
        # Filter to tokens in current universe that have data
        valid_tokens = [t for t in tokens if t in window_returns.columns]
        window_returns = window_returns[valid_tokens]
        
        # Fit PCA model
        model = PCAFactorModel(n_factors=self.n_factors)
        result = model.fit(window_returns)
        
        # Cache the result
        self.results_cache[timestamp] = result
        
        # Store eigenvector history
        self.eigenvector_history_1[timestamp] = pd.Series(
            result.eigenvectors[0, :], index=result.token_list
        )
        self.eigenvector_history_2[timestamp] = pd.Series(
            result.eigenvectors[1, :], index=result.token_list
        )
        
        return result
    
    def get_eigenvector_history_df(self, factor_index: int = 0) -> pd.DataFrame:
        """
        Get history of eigenvector weights as a DataFrame.
        
        Args:
            factor_index: Which factor (0 or 1)
            
        Returns:
            DataFrame with timestamps as rows and tokens as columns
        """
        if factor_index == 0:
            history = self.eigenvector_history_1
        else:
            history = self.eigenvector_history_2
        
        return pd.DataFrame(history).T


if __name__ == "__main__":
    # Test the PCA factor model
    from data_loader import DataLoader
    
    loader = DataLoader(
        prices_path="/mnt/user-data/uploads/1765084578463_coin_all_prices_full.csv",
        universe_path="/mnt/user-data/uploads/1765084578463_coin_universe_150K_40.csv"
    )
    
    # Get data for testing
    test_time = pd.to_datetime("2021-09-26T12:00:00+00:00")
    start_time = test_time - pd.Timedelta(hours=240)
    
    universe = loader.get_universe_at_time(test_time)
    tokens, prices = loader.get_common_tokens_with_valid_data(
        universe, start_time, test_time, min_valid_ratio=0.8
    )
    
    returns = loader.get_returns(prices)
    
    # Fit PCA model
    model = PCAFactorModel(n_factors=2)
    result = model.fit(returns)
    
    print(f"\nEigenvalues: {result.eigenvalues}")
    print(f"\nNumber of tokens: {len(result.token_list)}")
    print(f"\nFirst 5 tokens: {result.token_list[:5]}")
    print(f"\nEigenvector 1 (first 5): {result.eigenvectors[0, :5]}")
    print(f"\nFactor returns shape: {result.factor_returns.shape}")
