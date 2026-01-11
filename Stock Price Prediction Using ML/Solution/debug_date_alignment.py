"""
Debug date alignment between feature DataFrame and price CSV for a ticker.
Prints sample feature dates, price feed dates, intersection stats, and mismatch samples.
"""
from Mohapatra_SoumyaRanjan_project2 import load_and_prepare_data, ProjectConfig
import pandas as pd
import os

TICKER = 'AAME'
N_SAMPLE = 10

config = ProjectConfig()

print(f"Loading features for {TICKER}...")
df_features, ok = load_and_prepare_data(TICKER, config)
if not ok:
    print("Failed to load features")
    raise SystemExit(1)

print(f"Features shape: {df_features.shape}")

# Extract feature dates as MLStrategy would (normalize -> YYYY-MM-DD)
if 'Date' in df_features.columns:
    feat_dates = pd.to_datetime(df_features['Date'], errors='coerce').dt.normalize()
else:
    # if Date is index
    if isinstance(df_features.index, pd.DatetimeIndex):
        feat_dates = df_features.index.to_series().dt.normalize()
    else:
        # fallback: try first column
        feat_dates = pd.to_datetime(df_features.iloc[:, 0], errors='coerce').dt.normalize()

feat_keys = feat_dates.dropna().dt.strftime('%Y-%m-%d').tolist()

csv_path = os.path.join(config.STOCK_DATA_DIR, f"{TICKER.lower()}.csv")
price_df = pd.read_csv(csv_path)
if 'Date' in price_df.columns:
    price_df['Date'] = pd.to_datetime(price_df['Date'], errors='coerce')
    price_df.set_index('Date', inplace=True)

price_dates = pd.to_datetime(price_df.index).normalize()
# Drop NaT values to avoid mixed-type collections (e.g., float NaN)
price_dates = price_dates.dropna()
price_keys = price_dates.strftime('%Y-%m-%d').tolist()

print('\nSample feature date keys:')
print(feat_keys[:N_SAMPLE])
print('\nSample price feed date keys:')
print(price_keys[:N_SAMPLE])

set_feat = set(feat_keys)
set_price = set(price_keys)

common = set_feat & set_price
only_feat = set_feat - set_price
only_price = set_price - set_feat

print(f"\nCounts -> feature_dates={len(set_feat)}, price_dates={len(set_price)}, common={len(common)}")
only_feat_list = [d for d in only_feat if isinstance(d, str)]
only_price_list = [d for d in only_price if isinstance(d, str)]
print(f"Only in features (sample {min(10,len(only_feat_list))}): {sorted(only_feat_list)[:10]}")
print(f"Only in price (sample {min(10,len(only_price_list))}): {sorted(only_price_list)[:10]}")

if len(only_feat) > 0:
    print("\nFirst 20 feature-only dates (possible misalignment):")
    for d in sorted(list(only_feat))[:20]:
        print(' ', d)

if len(only_price) > 0:
    print("\nFirst 20 price-only dates (possible missing features):")
    for d in sorted(list(only_price))[:20]:
        print(' ', d)

print('\nDone.')
