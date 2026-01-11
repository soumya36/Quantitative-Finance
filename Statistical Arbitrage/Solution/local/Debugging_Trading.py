"""
Debugging script for Statistical Arbitrage Strategy
Analyzes transaction costs, trading frequency, and position changes
"""

import numpy as np
import pandas as pd
from collections import defaultdict

# Load the trading signals
BASE_PATH = '/Users/som/Desktop/Georgia Tech/Semester-1/Design & Implementation of Systems/Homework/Final Project/Solution/local'
signals_df = pd.read_csv(f'{BASE_PATH}/trading_signal.csv', index_col=0)
signals_df.index = pd.to_datetime(signals_df.index)

print("=" * 70)
print("TRADING SIGNAL ANALYSIS")
print("=" * 70)

print(f"\nSignals DataFrame shape: {signals_df.shape}")
print(f"Time range: {signals_df.index[0]} to {signals_df.index[-1]}")
print(f"Number of periods: {len(signals_df)}")

# Analyze position distribution
all_signals = signals_df.values.flatten()
all_signals = all_signals[~np.isnan(all_signals)]
print(f"\nOverall position distribution:")
print(f"  LONG (+1):  {np.sum(all_signals == 1):,} ({100*np.mean(all_signals == 1):.1f}%)")
print(f"  FLAT (0):   {np.sum(all_signals == 0):,} ({100*np.mean(all_signals == 0):.1f}%)")
print(f"  SHORT (-1): {np.sum(all_signals == -1):,} ({100*np.mean(all_signals == -1):.1f}%)")

# Count trades (position changes)
print("\n" + "=" * 70)
print("TRADE ANALYSIS")
print("=" * 70)

total_trades = 0
trade_types = defaultdict(int)
trades_per_period = []

for i in range(1, len(signals_df)):
    prev_row = signals_df.iloc[i-1]
    curr_row = signals_df.iloc[i]
    
    period_trades = 0
    for token in signals_df.columns:
        prev_pos = prev_row.get(token, 0)
        curr_pos = curr_row.get(token, 0)
        
        # Handle NaN
        if pd.isna(prev_pos):
            prev_pos = 0
        if pd.isna(curr_pos):
            curr_pos = 0
        
        if prev_pos != curr_pos:
            if prev_pos == 0 and curr_pos != 0:
                trade_types['open'] += 1
                period_trades += 1
            elif prev_pos != 0 and curr_pos == 0:
                trade_types['close'] += 1
                period_trades += 1
            else:  # reversal
                trade_types['reversal'] += 1
                period_trades += 2  # close + open
    
    total_trades += period_trades
    trades_per_period.append(period_trades)

print(f"\nTrade breakdown:")
print(f"  Opens:     {trade_types['open']:,}")
print(f"  Closes:    {trade_types['close']:,}")
print(f"  Reversals: {trade_types['reversal']:,}")
print(f"  Total trades: {total_trades:,}")

print(f"\nTrades per period statistics:")
trades_arr = np.array(trades_per_period)
print(f"  Mean:   {np.mean(trades_arr):.2f}")
print(f"  Median: {np.median(trades_arr):.0f}")
print(f"  Max:    {np.max(trades_arr)}")
print(f"  Min:    {np.min(trades_arr)}")
print(f"  Std:    {np.std(trades_arr):.2f}")

# Periods with any trades
periods_with_trades = np.sum(trades_arr > 0)
print(f"  Periods with trades: {periods_with_trades:,} ({100*periods_with_trades/len(trades_arr):.1f}%)")

# Count active positions per period
print("\n" + "=" * 70)
print("POSITION COUNT ANALYSIS")
print("=" * 70)

positions_per_period = []
for i in range(len(signals_df)):
    row = signals_df.iloc[i]
    active = sum(1 for v in row if pd.notna(v) and v != 0)
    positions_per_period.append(active)

pos_arr = np.array(positions_per_period)
print(f"\nActive positions per period:")
print(f"  Mean:   {np.mean(pos_arr):.2f}")
print(f"  Median: {np.median(pos_arr):.0f}")
print(f"  Max:    {np.max(pos_arr)}")
print(f"  Min:    {np.min(pos_arr)}")

# TRANSACTION COST CALCULATION
print("\n" + "=" * 70)
print("TRANSACTION COST CALCULATION")
print("=" * 70)

COST_PER_TRADE = 0.0005  # 5bp per side

# Method 1: Simple total
simple_cost = total_trades * COST_PER_TRADE
print(f"\nMethod 1 - Simple (trades × 5bp):")
print(f"  Total trades: {total_trades:,}")
print(f"  Cost per trade: {COST_PER_TRADE:.4f} (5bp)")
print(f"  Total cost: {simple_cost:.4f} ({100*simple_cost:.2f}%)")

# Method 2: Per-period normalized (current implementation)
cumulative_cost_method2 = 0
for i in range(1, len(signals_df)):
    prev_row = signals_df.iloc[i-1]
    
    # Count active positions at start of period
    active_positions = sum(1 for v in prev_row if pd.notna(v) and v != 0)
    
    if active_positions > 0:
        # This is the buggy calculation - it compounds!
        period_trades = trades_per_period[i-1]
        period_cost = (period_trades / active_positions) * COST_PER_TRADE
        cumulative_cost_method2 += period_cost

print(f"\nMethod 2 - Per-period normalized (BUGGY - current implementation):")
print(f"  Cumulative cost: {cumulative_cost_method2:.4f} ({100*cumulative_cost_method2:.2f}%)")
print(f"  This compounds over time and gives wrong results!")

# Method 3: Correct - cost as fraction of AUM per trade
# Each trade costs 5bp of the position value
# If equal-weighted, each position is 1/N of portfolio
# Trading one position costs 5bp × (1/N) of total portfolio
avg_positions = np.mean([p for p in positions_per_period if p > 0])
cost_per_position_trade = COST_PER_TRADE / avg_positions if avg_positions > 0 else 0
total_cost_method3 = total_trades * cost_per_position_trade

print(f"\nMethod 3 - Position-weighted:")
print(f"  Average positions: {avg_positions:.2f}")
print(f"  Cost per position trade: {cost_per_position_trade:.6f}")
print(f"  Total cost: {total_cost_method3:.4f} ({100*total_cost_method3:.2f}%)")

# Method 4: Correct cumulative (non-compounding)
# Track cost as absolute dollar amount, not return
print(f"\nMethod 4 - Dollar-based (non-compounding):")
print(f"  If $1M portfolio, each position = ${1000000/avg_positions:,.0f}")
print(f"  Cost per trade = ${1000000/avg_positions * COST_PER_TRADE:,.2f}")
print(f"  Total trading cost = ${total_trades * 1000000/avg_positions * COST_PER_TRADE:,.2f}")
print(f"  As % of initial AUM: {100 * total_trades * COST_PER_TRADE / avg_positions:.2f}%")

# Sample of position changes
print("\n" + "=" * 70)
print("SAMPLE POSITION CHANGES (first 20 periods with trades)")
print("=" * 70)

samples_shown = 0
for i in range(1, min(len(signals_df), 500)):
    if trades_per_period[i-1] > 0 and samples_shown < 20:
        prev_row = signals_df.iloc[i-1]
        curr_row = signals_df.iloc[i]
        
        changes = []
        for token in signals_df.columns:
            prev_pos = prev_row.get(token, 0)
            curr_pos = curr_row.get(token, 0)
            if pd.isna(prev_pos): prev_pos = 0
            if pd.isna(curr_pos): curr_pos = 0
            
            if prev_pos != curr_pos:
                changes.append(f"{token}: {int(prev_pos)} → {int(curr_pos)}")
        
        if changes:
            print(f"\n{signals_df.index[i]}: {len(changes)} changes")
            for c in changes[:5]:  # Show max 5 per period
                print(f"  {c}")
            if len(changes) > 5:
                print(f"  ... and {len(changes)-5} more")
            samples_shown += 1

# Turnover analysis
print("\n" + "=" * 70)
print("TURNOVER ANALYSIS")
print("=" * 70)

# One-way turnover = total trades / (2 * periods * avg_positions)
# Because opening and closing are counted separately
one_way_turnover = total_trades / (2 * len(signals_df) * avg_positions) if avg_positions > 0 else 0
annualized_turnover = one_way_turnover * 8760  # hourly to annual

print(f"\nHourly one-way turnover: {100*one_way_turnover:.2f}%")
print(f"Annualized one-way turnover: {100*annualized_turnover:.0f}%")
print(f"Average holding period: {1/one_way_turnover if one_way_turnover > 0 else 0:.1f} hours")

# This is extremely high turnover - the strategy is trading too frequently!
print("\n" + "=" * 70)
print("DIAGNOSIS")
print("=" * 70)
print(f"""
The issue is EXTREMELY HIGH TURNOVER:
- {total_trades:,} trades over {len(signals_df):,} hours
- Average {np.mean(trades_arr):.1f} position changes per hour
- This results in ~{100*annualized_turnover:.0f}% annual turnover

At 5bp per trade, this generates massive costs.

POSSIBLE FIXES:
1. The s-score thresholds may be too tight, causing frequent entry/exit
2. The OU parameters may be noisy, causing unstable s-scores
3. Need to add minimum holding period
4. Need wider entry/exit bands

Current thresholds:
- Entry: |s| > 1.25
- Exit long: s > -0.50  
- Exit short: s < 0.75

The gap between entry (1.25) and exit (0.50-0.75) is small,
so positions flip frequently as s-scores oscillate.
""")