"""
Ornstein-Uhlenbeck Model and S-Score Calculator
Implements the mean-reverting residual model for statistical arbitrage signals.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
from scipy import stats


@dataclass
class OUParameters:
    """Container for Ornstein-Uhlenbeck process parameters."""
    kappa: float      # Speed of mean reversion
    m: float          # Equilibrium mean
    sigma: float      # Volatility of the process
    sigma_eq: float   # Equilibrium standard deviation
    s_score: float    # Current s-score
    a: float          # AR(1) intercept
    b: float          # AR(1) coefficient


class OrnsteinUhlenbeckModel:
    """
    Implements the Ornstein-Uhlenbeck mean-reverting process model.
    
    The OU process is defined as:
        dX(t) = kappa * (m - X(t)) dt + sigma * dW(t)
    
    This is estimated via AR(1) regression on the cumulative residuals.
    """
    
    def __init__(self, dt: float = 1/8760):
        """
        Initialize the OU model.
        
        Args:
            dt: Time step in years (1/8760 for hourly data, since 8760 hours/year)
        """
        self.dt = dt
    
    def fit(self, residuals: np.ndarray) -> Optional[OUParameters]:
        """
        Estimate OU parameters from residual series.
        
        Args:
            residuals: Array of regression residuals (epsilon)
            
        Returns:
            OUParameters if estimation is valid, None otherwise
        """
        if len(residuals) < 10:
            return None
        
        # Compute cumulative residuals X_l = sum_{n=0}^{l} epsilon_n
        X = np.cumsum(residuals)
        
        # AR(1) regression: X_{l+1} = a + b * X_l + eta_{l+1}
        X_lag = X[:-1]
        X_lead = X[1:]
        
        # Remove any NaN values
        valid_mask = ~(np.isnan(X_lag) | np.isnan(X_lead))
        X_lag = X_lag[valid_mask]
        X_lead = X_lead[valid_mask]
        
        if len(X_lag) < 5:
            return None
        
        # Linear regression
        try:
            slope, intercept, _, _, _ = stats.linregress(X_lag, X_lead)
        except Exception:
            return None
        
        a = intercept
        b = slope
        
        # Check for valid mean-reversion (0 < b < 1)
        if b <= 0 or b >= 1:
            return None
        
        # Calculate residual variance
        eta = X_lead - (a + b * X_lag)
        var_eta = np.var(eta, ddof=1)
        
        if var_eta <= 0:
            return None
        
        # Convert AR(1) parameters to OU parameters using equation (A1)
        # kappa = -log(b) / dt  (note: using dt = 1/8760 for hourly)
        # Since we're using discrete time steps of 1 hour:
        kappa = -np.log(b) * 8760  # Annualized
        
        if kappa <= 0:
            return None
        
        # m = a / (1 - b)
        m = a / (1 - b)
        
        # sigma = sqrt(Variance(eta) * 2 * kappa / (1 - b^2))
        # But in discrete time: sigma^2 * (1 - e^(-2*kappa*dt)) / (2*kappa) = var_eta
        # Simplified for small dt: sigma = sqrt(var_eta * 2 * kappa / (1 - b^2))
        sigma = np.sqrt(var_eta * 2 * kappa / (1 - b**2))
        
        # sigma_eq = sigma / sqrt(2 * kappa)
        sigma_eq = np.sqrt(var_eta / (1 - b**2))
        
        # Current s-score: s = (X(t) - m) / sigma_eq
        # Since X(t) = X[-1] after regression artifact
        # But per the paper's Appendix A, the regression forces X_60 = 0
        # So s = -m / sigma_eq
        current_X = X[-1]  # This should be close to 0 due to regression
        
        # Use the centered mean approach from the paper
        s_score = (current_X - m) / sigma_eq if sigma_eq > 0 else 0
        
        return OUParameters(
            kappa=kappa,
            m=m,
            sigma=sigma,
            sigma_eq=sigma_eq,
            s_score=s_score,
            a=a,
            b=b
        )


class ResidualCalculator:
    """
    Calculates regression residuals for each token against PCA factors.
    
    The regression model is:
        R^i_k = beta_0 + beta_1 * F1_k + beta_2 * F2_k + epsilon^i_k
    """
    
    def __init__(self):
        """Initialize the residual calculator."""
        self.betas = {}  # Store regression coefficients for each token
    
    def calculate_residuals(self, 
                           token_returns: pd.Series,
                           factor_returns: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate residuals from regressing token returns on factor returns.
        
        Args:
            token_returns: Series of returns for a single token
            factor_returns: DataFrame with columns F1, F2 for factor returns
            
        Returns:
            Tuple of (residuals array, beta coefficients array)
        """
        # Align data
        common_idx = token_returns.index.intersection(factor_returns.index)
        y = token_returns.loc[common_idx].values
        X = factor_returns.loc[common_idx].values
        
        # Remove NaN values
        valid_mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        y = y[valid_mask]
        X = X[valid_mask]
        
        if len(y) < 10:
            return np.array([]), np.array([])
        
        # Add intercept term
        X_with_intercept = np.column_stack([np.ones(len(y)), X])
        
        # OLS regression
        try:
            betas, residuals_sum, rank, s = np.linalg.lstsq(X_with_intercept, y, rcond=None)
            residuals = y - X_with_intercept @ betas
        except Exception:
            return np.array([]), np.array([])
        
        return residuals, betas


class SScoreCalculator:
    """
    Calculates s-scores for all tokens in the universe.
    
    The s-score measures how many standard deviations the residual process
    is from its equilibrium, indicating trading signals.
    """
    
    def __init__(self, min_kappa: float = 8.4):
        """
        Initialize the s-score calculator.
        
        Args:
            min_kappa: Minimum kappa (speed of mean reversion) to accept
                       Default is 8.4 which corresponds to tau < 60/2 = 30 days
        """
        self.min_kappa = min_kappa
        self.ou_model = OrnsteinUhlenbeckModel()
        self.residual_calc = ResidualCalculator()
    
    def calculate_s_scores(self,
                          returns_df: pd.DataFrame,
                          factor_returns: pd.DataFrame,
                          tokens: list,
                          center_means: bool = True) -> Dict[str, Optional[OUParameters]]:
        """
        Calculate s-scores for all tokens.
        
        Args:
            returns_df: DataFrame of token returns
            factor_returns: DataFrame of factor returns (F1, F2)
            tokens: List of tokens to calculate s-scores for
            center_means: Whether to center the means across tokens (equation 18)
            
        Returns:
            Dictionary mapping token symbols to OUParameters (or None if invalid)
        """
        results = {}
        all_means = []
        valid_tokens = []
        
        # First pass: calculate OU parameters for all tokens
        for token in tokens:
            if token not in returns_df.columns:
                results[token] = None
                continue
            
            token_returns = returns_df[token]
            residuals, betas = self.residual_calc.calculate_residuals(
                token_returns, factor_returns
            )
            
            if len(residuals) < 10:
                results[token] = None
                continue
            
            ou_params = self.ou_model.fit(residuals)
            
            # Check if mean reversion is fast enough
            if ou_params is None or ou_params.kappa < self.min_kappa:
                results[token] = None
                continue
            
            results[token] = ou_params
            all_means.append(ou_params.m)
            valid_tokens.append(token)
        
        # Second pass: center means if requested (equation 18 in paper)
        if center_means and len(all_means) > 0:
            mean_of_means = np.mean(all_means)
            
            for token in valid_tokens:
                if results[token] is not None:
                    old_m = results[token].m
                    new_m = old_m - mean_of_means
                    sigma_eq = results[token].sigma_eq
                    
                    # Recalculate s-score with centered mean (equation A2)
                    # Since X(t) is forced to 0 by the regression:
                    new_s_score = -new_m / sigma_eq if sigma_eq > 0 else 0
                    
                    # Update the parameters
                    results[token] = OUParameters(
                        kappa=results[token].kappa,
                        m=new_m,
                        sigma=results[token].sigma,
                        sigma_eq=sigma_eq,
                        s_score=new_s_score,
                        a=results[token].a,
                        b=results[token].b
                    )
        
        return results
    
    def get_s_score(self, token: str, results: Dict[str, Optional[OUParameters]]) -> Optional[float]:
        """
        Get the s-score for a specific token.
        
        Args:
            token: Token symbol
            results: Dictionary from calculate_s_scores
            
        Returns:
            s-score value or None if not available
        """
        if token in results and results[token] is not None:
            return results[token].s_score
        return None


if __name__ == "__main__":
    # Test the OU model
    from data_loader import DataLoader
    from pca_factor_model import PCAFactorModel
    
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
    pca_model = PCAFactorModel(n_factors=2)
    pca_result = pca_model.fit(returns)
    
    # Calculate s-scores
    s_calc = SScoreCalculator()
    s_results = s_calc.calculate_s_scores(
        returns, pca_result.factor_returns, tokens
    )
    
    print("\nS-scores for tokens:")
    for token in ['BTC', 'ETH', 'BNB', 'SOL'][:4]:
        if token in s_results and s_results[token] is not None:
            params = s_results[token]
            print(f"{token}: s={params.s_score:.3f}, kappa={params.kappa:.2f}, m={params.m:.6f}")
        else:
            print(f"{token}: No valid parameters")
