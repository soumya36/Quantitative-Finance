"""
Inspector: load features and trained model for a given ticker and print
prediction distribution and sample signals.
"""

from Mohapatra_SoumyaRanjan_project2 import (
    load_and_prepare_data, train_and_evaluate_models, ProjectConfig
)
import pandas as pd

TICKER = 'AAME'
config = ProjectConfig()

print(f"Loading features for {TICKER}...")
df_features, ok = load_and_prepare_data(TICKER, config)
if not ok:
    print('Feature load failed. Exiting.')
    raise SystemExit(1)

print(f"Features shape: {df_features.shape}")

print('Training models (fast mode)...')
model_results = train_and_evaluate_models(df_features, TICKER, config)

model_data = model_results.get('random_forest') or model_results.get('svm')
if model_data is None:
    print('No model trained. Exiting.')
    raise SystemExit(1)

model = model_data['model']
feature_cols = model_data['feature_columns']
full_df = model_data['full_df'].copy()

X_all = full_df[feature_cols]

print('Making predictions on full dataset...')
preds = model.predict(X_all.values if hasattr(X_all, 'values') else X_all)
try:
    probs = model.predict_proba(X_all.values)[:, 1]
except Exception:
    probs = None

full_df['Pred'] = preds
if probs is not None:
    full_df['Pred_Prob'] = probs

print('\nPrediction distribution:')
print(full_df['Pred'].value_counts(dropna=False))

print('\nSample predictions (head):')
print(full_df[['Pred'] + (['Pred_Prob'] if probs is not None else [])].head(20))

# If a trading signal column exists in the pipeline, show it
for candidate in ['Signal', 'TradeSignal', 'EntrySignal']:
    if candidate in full_df.columns:
        print(f"\nFound signal column: {candidate}; sample:\n", full_df[candidate].head(20))
        break

print('\nDone.')
