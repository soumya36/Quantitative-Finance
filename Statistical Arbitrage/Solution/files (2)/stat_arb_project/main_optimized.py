"""
Main Execution Script for Statistical Arbitrage Project - Optimized Version
Runs all required tasks with optimized performance.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, '/home/claude/stat_arb_project')

from data_loader import DataLoader
from trading_signals import TradeParameters, PerformanceMetrics
from strategy_optimized import OptimizedStatArbStrategy

# Configuration
PRICES_PATH = "/mnt/user-data/uploads/1765084578463_coin_all_prices_full.csv"
UNIVERSE_PATH = "/mnt/user-data/uploads/1765084578463_coin_universe_150K_40.csv"
OUTPUT_DIR = "/mnt/user-data/outputs"

# Testing period
TEST_START = "2021-09-26T00:00:00"
TEST_END = "2022-09-25T23:00:00"

# Strategy parameters
WINDOW_SIZE = 240
N_FACTORS = 2
MIN_VALID_RATIO = 0.8
SAMPLE_RATE = 4  # Sample every 4 hours for faster execution

TRADE_PARAMS = TradeParameters(
    s_bo=1.25,
    s_so=1.25,
    s_bc=0.75,
    s_sc=0.50
)


def ensure_output_dir():
    """Create output directory."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")


def run_task_1(strategy):
    """Task 1: Eigenportfolio analysis."""
    print("\n" + "="*60)
    print("TASK 1: Eigenportfolio Analysis")
    print("="*60)
    
    # Task 1a: Save eigenvector CSV files
    print("\nTask 1a: Saving eigenvector CSV files...")
    
    ev1_df = strategy.get_eigenvector_df(factor=1)
    ev2_df = strategy.get_eigenvector_df(factor=2)
    
    ev1_path = os.path.join(OUTPUT_DIR, "task1a_1.csv")
    ev2_path = os.path.join(OUTPUT_DIR, "task1a_2.csv")
    
    ev1_df.to_csv(ev1_path)
    ev2_df.to_csv(ev2_path)
    
    print(f"  Saved: {ev1_path} (shape: {ev1_df.shape})")
    print(f"  Saved: {ev2_path} (shape: {ev2_df.shape})")
    
    # Task 1b: Plot cumulative returns
    print("\nTask 1b: Plotting cumulative returns...")
    
    cum_returns = strategy.calculate_eigenportfolio_cumulative_returns(TEST_START, TEST_END)
    
    if len(cum_returns) > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        labels = ['Eigenportfolio 1', 'Eigenportfolio 2', 'BTC', 'ETH']
        
        for i, col in enumerate(cum_returns.columns):
            ax.plot(cum_returns.index, cum_returns[col] * 100,
                   label=labels[i], color=colors[i], linewidth=1.5)
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Cumulative Return (%)', fontsize=12)
        ax.set_title('Cumulative Returns: Eigenportfolios vs BTC & ETH\n(2021-09-26 to 2022-09-25)',
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        plot_path = os.path.join(OUTPUT_DIR, "task1b_cumulative_returns.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {plot_path}")
    
    return cum_returns


def run_task_2(strategy):
    """Task 2: Plot eigenportfolio weights."""
    print("\n" + "="*60)
    print("TASK 2: Eigenportfolio Weights")
    print("="*60)
    
    timestamps = [
        pd.to_datetime("2021-09-26T12:00:00+00:00"),
        pd.to_datetime("2022-04-15T20:00:00+00:00")
    ]
    
    ev1_df = strategy.get_eigenvector_df(factor=1)
    ev2_df = strategy.get_eigenvector_df(factor=2)
    
    for ts in timestamps:
        print(f"\nPlotting weights at {ts}...")
        
        # Find nearest timestamp
        if len(ev1_df) == 0:
            print("  No data available")
            continue
            
        nearest_idx = ev1_df.index.get_indexer([ts], method='nearest')[0]
        nearest_ts = ev1_df.index[nearest_idx]
        
        ev1 = ev1_df.loc[nearest_ts].dropna().sort_values(ascending=False)
        ev2 = ev2_df.loc[nearest_ts].dropna().sort_values(ascending=False)
        
        ts_str = ts.strftime("%Y-%m-%d_%H%M")
        
        # Eigenvector 1
        fig1, ax1 = plt.subplots(figsize=(14, 6))
        x = np.arange(len(ev1))
        colors = ['green' if w > 0 else 'red' for w in ev1.values]
        ax1.bar(x, ev1.values, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels(ev1.index, rotation=90, fontsize=8)
        ax1.set_xlabel('Token (sorted by weight)', fontsize=12)
        ax1.set_ylabel('Eigenvector Component', fontsize=12)
        ax1.set_title(f'First Eigenvector at {ts.strftime("%Y-%m-%d %H:%M")}',
                     fontsize=14, fontweight='bold')
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax1.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        path1 = os.path.join(OUTPUT_DIR, f"task2_eigenvector1_{ts_str}.png")
        plt.savefig(path1, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path1}")
        
        # Eigenvector 2
        fig2, ax2 = plt.subplots(figsize=(14, 6))
        x = np.arange(len(ev2))
        colors = ['green' if w > 0 else 'red' for w in ev2.values]
        ax2.bar(x, ev2.values, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(ev2.index, rotation=90, fontsize=8)
        ax2.set_xlabel('Token (sorted by weight)', fontsize=12)
        ax2.set_ylabel('Eigenvector Component', fontsize=12)
        ax2.set_title(f'Second Eigenvector at {ts.strftime("%Y-%m-%d %H:%M")}',
                     fontsize=14, fontweight='bold')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        path2 = os.path.join(OUTPUT_DIR, f"task2_eigenvector2_{ts_str}.png")
        plt.savefig(path2, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path2}")


def run_task_3(strategy):
    """Task 3: Plot s-score evolution."""
    print("\n" + "="*60)
    print("TASK 3: S-Score Evolution")
    print("="*60)
    
    for token in ['BTC', 'ETH']:
        print(f"\nPlotting s-score for {token}...")
        
        s_scores = strategy.get_s_score_for_token(token)
        
        start = pd.to_datetime("2021-09-26T00:00:00")
        end = pd.to_datetime("2021-10-25T23:00:00")
        
        s_scores = s_scores[(s_scores.index >= start) & (s_scores.index <= end)].dropna()
        
        if len(s_scores) == 0:
            print(f"  No data for {token}")
            continue
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(s_scores.index, s_scores.values, color='#1f77b4', linewidth=1.5, label='S-score')
        
        ax.axhline(y=1.25, color='red', linestyle='--', linewidth=1, alpha=0.7, label='Sell (+1.25)')
        ax.axhline(y=-1.25, color='green', linestyle='--', linewidth=1, alpha=0.7, label='Buy (-1.25)')
        ax.axhline(y=0.75, color='orange', linestyle=':', linewidth=1, alpha=0.7, label='Close short (0.75)')
        ax.axhline(y=-0.50, color='purple', linestyle=':', linewidth=1, alpha=0.7, label='Close long (-0.50)')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('S-score', fontsize=12)
        ax.set_title(f'S-score Evolution for {token}\n(2021-09-26 to 2021-10-25)',
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        path = os.path.join(OUTPUT_DIR, f"task3_s_score_{token}.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {path}")
        print(f"  Range: [{s_scores.min():.3f}, {s_scores.max():.3f}]")


def run_task_4(strategy, results):
    """Task 4: Trading performance."""
    print("\n" + "="*60)
    print("TASK 4: Trading Performance")
    print("="*60)
    
    # Task 4a: Save trading signals
    print("\nTask 4a: Saving trading signals...")
    signals_path = os.path.join(OUTPUT_DIR, "trading_signal.csv")
    strategy.save_signals_csv(signals_path)
    
    # Task 4b: Plots
    print("\nTask 4b: Creating performance plots...")
    
    equity = results['equity_series']
    returns = results['returns_series']
    sharpe = results['sharpe_ratio']
    max_dd = results['max_drawdown']
    
    # Cumulative Return Plot
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    cumulative_returns = (equity / equity.iloc[0] - 1) * 100
    
    ax1.plot(cumulative_returns.index, cumulative_returns.values, color='#1f77b4', linewidth=1.5)
    ax1.fill_between(cumulative_returns.index, 0, cumulative_returns.values, alpha=0.3, color='#1f77b4')
    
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
    
    plt.savefig(os.path.join(OUTPUT_DIR, "cumulative_return.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: cumulative_return.png")
    
    # Histogram
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    returns_clean = returns.dropna() * 100
    
    ax2.hist(returns_clean, bins=100, color='#1f77b4', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax2.axvline(x=returns_clean.mean(), color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {returns_clean.mean():.4f}%')
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=1)
    
    ax2.set_xlabel('Return (%)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title(f'Distribution of Returns\nStd: {returns_clean.std():.4f}%',
                 fontsize=14, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(os.path.join(OUTPUT_DIR, "hist_return.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: hist_return.png")
    
    # Task 4c: Performance metrics
    print("\n" + "="*40)
    print("PERFORMANCE METRICS")
    print("="*40)
    print(f"  SHARPE RATIO:      {sharpe:.4f}")
    print(f"  MAX DRAWDOWN:      {max_dd*100:.2f}%")
    print(f"  CUMULATIVE RETURN: {results['cumulative_return']*100:.2f}%")
    print(f"  ANNUALIZED VOL:    {results['volatility']*100:.2f}%")
    print(f"  NUMBER OF TRADES:  {results['num_trades']}")
    print("="*40)
    
    # Save metrics
    with open(os.path.join(OUTPUT_DIR, "performance_metrics.txt"), 'w') as f:
        f.write("Statistical Arbitrage - Performance Metrics\n")
        f.write("="*50 + "\n\n")
        f.write(f"Testing Period: {TEST_START} to {TEST_END}\n")
        f.write(f"Sample Rate: Every {SAMPLE_RATE} hours\n\n")
        f.write(f"SHARPE RATIO:      {sharpe:.4f}\n")
        f.write(f"MAX DRAWDOWN:      {max_dd*100:.2f}%\n")
        f.write(f"CUMULATIVE RETURN: {results['cumulative_return']*100:.2f}%\n")
        f.write(f"ANNUALIZED VOL:    {results['volatility']*100:.2f}%\n")
        f.write(f"NUMBER OF TRADES:  {results['num_trades']}\n")


def main():
    """Main execution function."""
    print("\n" + "="*60)
    print("STATISTICAL ARBITRAGE STRATEGY - FINAL PROJECT")
    print("ISyE 6767 Computational Finance")
    print("="*60)
    
    ensure_output_dir()
    
    print("\nInitializing strategy...")
    strategy = OptimizedStatArbStrategy(
        prices_path=PRICES_PATH,
        universe_path=UNIVERSE_PATH,
        window_size=WINDOW_SIZE,
        n_factors=N_FACTORS,
        min_valid_ratio=MIN_VALID_RATIO,
        trade_params=TRADE_PARAMS
    )
    
    print(f"\nRunning backtest (sampling every {SAMPLE_RATE} hours)...")
    results = strategy.run_backtest(
        start_time=TEST_START,
        end_time=TEST_END,
        verbose=True,
        sample_rate=SAMPLE_RATE
    )
    
    if 'error' in results:
        print(f"Error: {results['error']}")
        return
    
    run_task_1(strategy)
    run_task_2(strategy)
    run_task_3(strategy)
    run_task_4(strategy, results)
    
    print("\n" + "="*60)
    print("EXECUTION COMPLETE")
    print("="*60)
    print(f"\nOutput files in: {OUTPUT_DIR}")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")
    
    return results


if __name__ == "__main__":
    results = main()
