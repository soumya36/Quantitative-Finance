"""
Visualization Module for Statistical Arbitrage Strategy
Creates all required plots for the project report.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Optional, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class StrategyVisualizer:
    """
    Creates visualizations for the statistical arbitrage strategy.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 6)):
        """
        Initialize the visualizer.
        
        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
        plt.style.use('seaborn-v0_8-whitegrid')
    
    def plot_cumulative_returns(self,
                                cumulative_returns_df: pd.DataFrame,
                                title: str = "Cumulative Returns",
                                save_path: Optional[str] = None) -> None:
        """
        Plot cumulative returns for multiple assets.
        
        Args:
            cumulative_returns_df: DataFrame with cumulative returns
            title: Plot title
            save_path: Path to save figure (optional)
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        for i, col in enumerate(cumulative_returns_df.columns):
            ax.plot(cumulative_returns_df.index, 
                   cumulative_returns_df[col] * 100,
                   label=col,
                   color=colors[i % len(colors)],
                   linewidth=1.5)
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Cumulative Return (%)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Format x-axis dates
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved figure to {save_path}")
        
        plt.show()
    
    def plot_eigenportfolio_weights(self,
                                    weights: pd.Series,
                                    factor_num: int,
                                    timestamp: pd.Timestamp,
                                    save_path: Optional[str] = None) -> None:
        """
        Plot eigenportfolio weights sorted by value (like Figures 4-5 in paper).
        
        Args:
            weights: Series of weights with token names as index
            factor_num: Factor number (1 or 2)
            timestamp: Timestamp for the title
            save_path: Path to save figure (optional)
        """
        # Sort weights from largest to smallest
        sorted_weights = weights.sort_values(ascending=False)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Create bar plot
        x = np.arange(len(sorted_weights))
        colors = ['green' if w > 0 else 'red' for w in sorted_weights.values]
        
        bars = ax.bar(x, sorted_weights.values, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # Add token labels
        ax.set_xticks(x)
        ax.set_xticklabels(sorted_weights.index, rotation=90, fontsize=8)
        
        ax.set_xlabel('Token (sorted by weight)', fontsize=12)
        ax.set_ylabel('Eigenvector Component', fontsize=12)
        ax.set_title(f'Eigenvector {factor_num} at {timestamp.strftime("%Y-%m-%d %H:%M")}',
                    fontsize=14, fontweight='bold')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved figure to {save_path}")
        
        plt.show()
    
    def plot_s_score_evolution(self,
                               s_scores: pd.Series,
                               token: str,
                               thresholds: Tuple[float, float, float, float] = (1.25, 1.25, 0.75, 0.5),
                               save_path: Optional[str] = None) -> None:
        """
        Plot the evolution of s-score for a token (like Figure 7 in paper).
        
        Args:
            s_scores: Series of s-scores over time
            token: Token symbol
            thresholds: (s_bo, s_so, s_bc, s_sc) trading thresholds
            save_path: Path to save figure (optional)
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot s-score
        ax.plot(s_scores.index, s_scores.values, 
               color='#1f77b4', linewidth=1.5, label='S-score')
        
        # Add threshold lines
        s_bo, s_so, s_bc, s_sc = thresholds
        
        ax.axhline(y=s_so, color='red', linestyle='--', 
                   linewidth=1, alpha=0.7, label=f'Sell threshold (+{s_so})')
        ax.axhline(y=-s_bo, color='green', linestyle='--', 
                   linewidth=1, alpha=0.7, label=f'Buy threshold (-{s_bo})')
        ax.axhline(y=s_bc, color='orange', linestyle=':', 
                   linewidth=1, alpha=0.7, label=f'Close short ({s_bc})')
        ax.axhline(y=-s_sc, color='purple', linestyle=':', 
                   linewidth=1, alpha=0.7, label=f'Close long (-{s_sc})')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        # Fill regions
        ax.fill_between(s_scores.index, s_so, ax.get_ylim()[1], 
                        alpha=0.1, color='red')
        ax.fill_between(s_scores.index, -s_bo, ax.get_ylim()[0], 
                        alpha=0.1, color='green')
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('S-score', fontsize=12)
        ax.set_title(f'S-score Evolution for {token}', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Format x-axis dates
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved figure to {save_path}")
        
        plt.show()
    
    def plot_strategy_performance(self,
                                  equity_series: pd.Series,
                                  returns_series: pd.Series,
                                  sharpe: float,
                                  max_dd: float,
                                  save_cumulative_path: Optional[str] = None,
                                  save_histogram_path: Optional[str] = None) -> None:
        """
        Plot strategy cumulative return and returns histogram.
        
        Args:
            equity_series: Series of equity values
            returns_series: Series of returns
            sharpe: Sharpe ratio
            max_dd: Maximum drawdown
            save_cumulative_path: Path to save cumulative return figure
            save_histogram_path: Path to save histogram figure
        """
        # Plot 1: Cumulative Returns
        fig1, ax1 = plt.subplots(figsize=self.figsize)
        
        cumulative_returns = (equity_series / equity_series.iloc[0] - 1) * 100
        
        ax1.plot(cumulative_returns.index, cumulative_returns.values,
                color='#1f77b4', linewidth=1.5)
        ax1.fill_between(cumulative_returns.index, 0, cumulative_returns.values,
                        alpha=0.3, color='#1f77b4')
        
        ax1.set_xlabel('Date', fontsize=12)
        ax1.set_ylabel('Cumulative Return (%)', fontsize=12)
        ax1.set_title(f'Strategy Cumulative Return\nSharpe: {sharpe:.4f}, Max DD: {max_dd*100:.2f}%',
                     fontsize=14, fontweight='bold')
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax1.grid(True, alpha=0.3)
        
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_cumulative_path:
            plt.savefig(save_cumulative_path, dpi=150, bbox_inches='tight')
            print(f"Saved cumulative return figure to {save_cumulative_path}")
        
        plt.show()
        
        # Plot 2: Returns Histogram
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        
        returns_clean = returns_series.dropna() * 100  # Convert to percentage
        
        ax2.hist(returns_clean, bins=100, color='#1f77b4', 
                alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # Add statistics
        mean_ret = returns_clean.mean()
        std_ret = returns_clean.std()
        
        ax2.axvline(x=mean_ret, color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {mean_ret:.4f}%')
        ax2.axvline(x=0, color='black', linestyle='-', linewidth=1)
        
        ax2.set_xlabel('Hourly Return (%)', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title(f'Distribution of Hourly Returns\nStd: {std_ret:.4f}%',
                     fontsize=14, fontweight='bold')
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_histogram_path:
            plt.savefig(save_histogram_path, dpi=150, bbox_inches='tight')
            print(f"Saved histogram figure to {save_histogram_path}")
        
        plt.show()
    
    def create_summary_dashboard(self,
                                 equity_series: pd.Series,
                                 returns_series: pd.Series,
                                 metrics: dict,
                                 save_path: Optional[str] = None) -> None:
        """
        Create a summary dashboard with multiple plots.
        
        Args:
            equity_series: Series of equity values
            returns_series: Series of returns
            metrics: Dictionary of performance metrics
            save_path: Path to save figure (optional)
        """
        fig = plt.figure(figsize=(16, 10))
        
        # Cumulative Returns (top left)
        ax1 = fig.add_subplot(2, 2, 1)
        cumulative_returns = (equity_series / equity_series.iloc[0] - 1) * 100
        ax1.plot(cumulative_returns.index, cumulative_returns.values, color='#1f77b4')
        ax1.fill_between(cumulative_returns.index, 0, cumulative_returns.values, alpha=0.3)
        ax1.set_title('Cumulative Return (%)', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        
        # Returns Histogram (top right)
        ax2 = fig.add_subplot(2, 2, 2)
        returns_clean = returns_series.dropna() * 100
        ax2.hist(returns_clean, bins=100, color='#2ca02c', alpha=0.7, edgecolor='black')
        ax2.axvline(x=returns_clean.mean(), color='red', linestyle='--', linewidth=2)
        ax2.set_title('Returns Distribution', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Hourly Return (%)')
        ax2.grid(True, alpha=0.3)
        
        # Drawdown (bottom left)
        ax3 = fig.add_subplot(2, 2, 3)
        rolling_max = equity_series.expanding().max()
        drawdown = (equity_series - rolling_max) / rolling_max * 100
        ax3.fill_between(drawdown.index, 0, drawdown.values, color='red', alpha=0.5)
        ax3.set_title('Drawdown (%)', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # Metrics Table (bottom right)
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.axis('off')
        
        metrics_text = f"""
        Performance Metrics
        ─────────────────────────
        
        Sharpe Ratio:        {metrics.get('sharpe_ratio', 0):.4f}
        
        Max Drawdown:        {metrics.get('max_drawdown', 0)*100:.2f}%
        
        Cumulative Return:   {metrics.get('cumulative_return', 0)*100:.2f}%
        
        Annualized Vol:      {metrics.get('volatility', 0)*100:.2f}%
        
        Number of Trades:    {metrics.get('num_trades', 0):,}
        """
        
        ax4.text(0.1, 0.5, metrics_text, fontsize=14, fontfamily='monospace',
                verticalalignment='center', transform=ax4.transAxes,
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved dashboard to {save_path}")
        
        plt.show()


if __name__ == "__main__":
    # Test visualization
    visualizer = StrategyVisualizer()
    
    # Create test data
    dates = pd.date_range(start='2021-01-01', periods=100, freq='D')
    test_returns = pd.Series(np.random.normal(0.001, 0.02, 100), index=dates)
    test_equity = (1 + test_returns).cumprod() * 1000000
    
    print("Testing cumulative return plot...")
    # visualizer.plot_strategy_performance(
    #     test_equity, test_returns, 
    #     sharpe=1.5, max_dd=0.15
    # )
