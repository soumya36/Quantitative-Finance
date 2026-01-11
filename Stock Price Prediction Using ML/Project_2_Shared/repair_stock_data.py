"""
Script: repair_stock_data.py
- Scans `stock_data/` for malformed CSVs (non-numeric entries in numeric columns or too-short data)
- Attempts to re-download bad files using DataLoader.download_stock_data
- Overwrites fixed files in `stock_data/` when re-download succeeds
- Produces a small summary printed to console and saved to `repair_summary.json`
"""
import os
import json
import pandas as pd
from Mohapatra_SoumyaRanjan_module1 import DataLoader

STOCK_DIR = 'stock_data'
MIN_ROWS = 120  # require at least ~120 rows
NUMERIC_COLS = ['Open','High','Low','Close','Volume']

summary = {
    'scanned': 0,
    'too_short': [],
    'non_numeric': [],
    're_downloaded': [],
    'failed_redownload': []
}

loader = DataLoader()

for fname in os.listdir(STOCK_DIR):
    if not fname.lower().endswith('.csv'):
        continue
    ticker = os.path.splitext(fname)[0].upper()
    path = os.path.join(STOCK_DIR, fname)
    summary['scanned'] += 1
    try:
        df = pd.read_csv(path)
    except Exception as e:
        summary['non_numeric'].append({'ticker': ticker, 'reason': 'read-error', 'error': str(e)})
        continue

    # Quick check for length
    if len(df) < MIN_ROWS:
        summary['too_short'].append(ticker)
        # try redownload
        data = loader.download_stock_data(ticker)
        if not data.empty and len(data) >= MIN_ROWS:
            loader.save_to_csv(data, ticker, output_dir=STOCK_DIR)
            summary['re_downloaded'].append(ticker)
        else:
            summary['failed_redownload'].append(ticker)
        continue

    # Check numeric columns
    bad_cols = {}
    for col in NUMERIC_COLS:
        if col in df.columns:
            # find non-numeric entries
            non_numeric = df[~pd.to_numeric(df[col], errors='coerce').notna()]
            if not non_numeric.empty:
                bad_cols[col] = int(len(non_numeric))
        else:
            bad_cols[col] = 'missing'

    if bad_cols:
        # If any column has non-numeric entries or missing, attempt redownload
        summary['non_numeric'].append({'ticker': ticker, 'bad_cols': bad_cols})
        data = loader.download_stock_data(ticker)
        if not data.empty and len(data) >= MIN_ROWS:
            loader.save_to_csv(data, ticker, output_dir=STOCK_DIR)
            summary['re_downloaded'].append(ticker)
        else:
            summary['failed_redownload'].append(ticker)

# Save summary
with open('repair_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print('Repair scan complete. Summary:')
print(json.dumps(summary, indent=2))
