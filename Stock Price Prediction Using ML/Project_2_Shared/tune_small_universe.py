"""Lightweight tuning for small universe tickers.
Skips WBA and HIBB, runs a small GridSearchCV for RandomForest and trains XGBoost if available.
Saves results to tuned_results.csv
"""
import os
import glob
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score

ROOT = os.path.dirname(__file__)
STOCK_DIR = os.path.join(ROOT, 'stock_data')
SMALL_RESULTS = os.path.join(ROOT, 'small_universe_results.csv')
OUT_CSV = os.path.join(ROOT, 'tuned_results.csv')

SKIP = {'WBA', 'HIBB'}
TARGET_TICKERS = []
# read small universe order from project file small list: extract tickers from small_universe_results.csv unique
if os.path.exists(SMALL_RESULTS):
    df_prev = pd.read_csv(SMALL_RESULTS)
    TARGET_TICKERS = sorted(df_prev['Ticker'].unique())
else:
    # fallback small list
    TARGET_TICKERS = ['FIX','TSLA','CNP','DLTR','WMS','HAS','RHI','TGT','WBA','HIBB']

TARGET_TICKERS = [t for t in TARGET_TICKERS if t not in SKIP]

def load_features_from_csv(ticker):
    path = os.path.join(STOCK_DIR, f"{ticker.lower()}.csv")
    if not os.path.exists(path):
        path = os.path.join(STOCK_DIR, f"{ticker}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    df = pd.read_csv(path, parse_dates=['Date'], infer_datetime_format=True)
    # assume features are precomputed in these CSVs; try to find 'Target' column
    if 'Target' not in df.columns:
        raise ValueError(f"No Target column in {path}")
    df = df.sort_values('Date').dropna()
    return df


def run_for_ticker(ticker):
    try:
        df = load_features_from_csv(ticker)
    except Exception as e:
        return {'Ticker': ticker, 'error': str(e)}

    X = df.drop(columns=['Date','Target'], errors='ignore')
    y = df['Target'].astype(int)

    # time split
    split = int(len(df)*0.6)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    results = {'Ticker': ticker}

    # baseline RF
    rf = RandomForestClassifier(random_state=42, n_jobs=1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    results.update({'RF_base_acc': accuracy_score(y_test, y_pred), 'RF_base_prec': precision_score(y_test, y_pred, zero_division=0)})

    # small gridsearch
    param_grid = {'n_estimators': [50,100], 'max_depth': [5,10,None], 'min_samples_split': [2,5]}
    tscv = TimeSeriesSplit(n_splits=3)
    gscv = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=tscv, scoring='precision', n_jobs=1)
    gscv.fit(X_train, y_train)
    best = gscv.best_estimator_
    y_pred_b = best.predict(X_test)
    results.update({'RF_gs_acc': accuracy_score(y_test, y_pred_b), 'RF_gs_prec': precision_score(y_test, y_pred_b, zero_division=0), 'RF_best_params': str(gscv.best_params_)})

    # try xgboost if installed
    try:
        import xgboost as xgb
        xgb_clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        xgb_clf.fit(X_train, y_train)
        y_x = xgb_clf.predict(X_test)
        results.update({'XGB_acc': accuracy_score(y_test, y_x), 'XGB_prec': precision_score(y_test, y_x, zero_division=0)})
    except Exception as e:
        results.update({'XGB_acc': None, 'XGB_prec': None, 'XGB_error': str(e)})

    return results


def main():
    rows = []
    for t in TARGET_TICKERS:
        print(f'Processing {t}...')
        r = run_for_ticker(t)
        rows.append(r)
        print(r)
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    print('Saved', OUT_CSV)

if __name__ == '__main__':
    main()
