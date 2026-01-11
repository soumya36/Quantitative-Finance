"""
CSV File Validator - Checks which files are good and which are corrupted
"""
import pandas as pd
import os

print("Scanning stock_data folder for corrupted CSV files...")
print("="*80)

if not os.path.exists('stock_data'):
    print("ERROR: stock_data folder not found!")
    exit(1)

csv_files = [f for f in os.listdir('stock_data') if f.endswith('.csv')]
print(f"Found {len(csv_files)} CSV files\n")

good_files = []
corrupted_files = []
other_issues = []

for i, filename in enumerate(csv_files):
    if (i + 1) % 100 == 0:
        print(f"Progress: {i+1}/{len(csv_files)} ({i*100//len(csv_files)}%)")
    
    try:
        df = pd.read_csv(f'stock_data/{filename}')
        
        # Flatten columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        new_columns = []
        for col in df.columns:
            if isinstance(col, tuple):
                new_columns.append(col[0])
            else:
                new_columns.append(col)
        df.columns = new_columns
        
        # Check for corrupted data
        is_corrupted = False
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        for col in numeric_cols:
            if col in df.columns:
                if df[col].dtype == 'object':
                    max_str_len = df[col].astype(str).str.len().max()
                    if max_str_len > 50:
                        corrupted_files.append((filename, f"Column {col} has corrupted data"))
                        is_corrupted = True
                        break
        
        if not is_corrupted:
            # Check if has minimum required data
            if len(df) < 300:
                other_issues.append((filename, f"Only {len(df)} rows (need 300+)"))
            else:
                good_files.append(filename)
    
    except Exception as e:
        other_issues.append((filename, str(e)))

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"✓ Good files: {len(good_files)}")
print(f"✗ Corrupted files: {len(corrupted_files)}")
print(f"⚠ Other issues: {len(other_issues)}")

if corrupted_files:
    print(f"\nFirst 20 corrupted files:")
    for filename, reason in corrupted_files[:20]:
        print(f"  - {filename}: {reason}")

if good_files:
    print(f"\nFirst 20 good files:")
    for filename in good_files[:20]:
        print(f"  ✓ {filename}")
    
    # Save good files list
    with open('good_tickers.txt', 'w') as f:
        for filename in good_files:
            ticker = filename.replace('.csv', '').upper()
            f.write(ticker + '\n')
    print(f"\n✓ Saved list of {len(good_files)} good tickers to: good_tickers.txt")

print("\n" + "="*80)
print("Recommendation:")
if len(good_files) >= 200:
    print(f"  You have {len(good_files)} good files - enough to run the project!")
    print(f"  The code will automatically skip corrupted files.")
else:
    print(f"  WARNING: Only {len(good_files)} good files found.")
    print(f"  You may need to re-download stock data or use different sources.")
