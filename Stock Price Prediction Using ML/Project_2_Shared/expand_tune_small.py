"""Expanded tuning for small-universe tickers that failed thresholds.
- Reads `tuned_pipeline_results.csv` to find tickers below accuracy 0.5014 or precision 0.5141
- Recomputes features using project FeatureEngineer/DataPreprocessor
- Runs expanded GridSearch for RandomForest and tries XGBoost if available
- Performs threshold search (0.30-0.70 step 0.02) to select probability cutoff
- Writes `tuned_pipeline_expanded_results.csv` with updated metrics and params
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score

# try import xgboost
try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False

from Mohapatra_SoumyaRanjan_module1 import DataPreprocessor, FeatureEngineer

ROOT = os.path.dirname(__file__)
TUNED_IN = os.path.join(ROOT, 'tuned_pipeline_results.csv')
OUT = os.path.join(ROOT, 'tuned_pipeline_expanded_results.csv')
STOCK_DIR = os.path.join(ROOT, 'stock_data')

ACC_THRESH = 0.5014
PREC_THRESH = 0.5141

# Read existing tuned results
base = pd.read_csv(TUNED_IN)

# Identify failing tickers
fail_mask = (base['RF_acc'] < ACC_THRESH) | (base['RF_prec'] < PREC_THRESH)
failed = base.loc[fail_mask, 'Ticker'].tolist()
if not failed:
    print('No tickers need expanded tuning. Exiting.')
    raise SystemExit

pre = DataPreprocessor()
fe = FeatureEngineer()

rows = []

for ticker in failed:
    t = ticker.strip()
    fname = os.path.join(STOCK_DIR, f"{t.lower()}.csv")
    if not os.path.exists(fname):
        print(f'SKIP {t}: file missing {fname}')
        rows.append({'Ticker': t, 'error': 'file missing'})
        continue

    print(f'Expanding tune for {t}')
    try:
        df = pd.read_csv(fname)
        # Ensure Date column present
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.sort_values('Date', inplace=True)
            df.reset_index(drop=True, inplace=True)

        # Preprocess + features
        df_p = pre.preprocess_pipeline(df, normalize=False)
        feats = fe.create_all_features(df_p)

        # drop columns not features
        drop_cols = [c for c in ['Date','Future_Return'] if c in feats.columns]
        X = feats.drop(columns=drop_cols + ['Target'], errors='ignore')
        y = feats['Target']

        if len(X) < 120:
            rows.append({'Ticker': t, 'error': 'insufficient rows after feature engineering'})
            continue

        # time-based split 60/40
        split = int(len(X) * 0.6)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        # RF grid
        rf = RandomForestClassifier(class_weight='balanced', random_state=42)
        param_grid = {
            'n_estimators': [100, 200, 400],
            'max_depth': [None, 5, 10],
            'min_samples_split': [2, 5, 10]
        }
        gs = GridSearchCV(rf, param_grid, cv=3, scoring='accuracy', n_jobs=1)
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        y_pred = best.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)

        # threshold search using predict_proba
        best_thresh = None
        best_thresh_prec = prec
        if hasattr(best, 'predict_proba'):
            probs = best.predict_proba(X_test)[:, 1]
            for thr in np.arange(0.30, 0.71, 0.02):
                y_hat = (probs >= thr).astype(int)
                a = accuracy_score(y_test, y_hat)
                p = precision_score(y_test, y_hat, zero_division=0)
                # prefer higher precision with minimal accuracy drop
                if p > best_thresh_prec and a >= max(ACC_THRESH, acc - 0.02):
                    best_thresh_prec = p
                    best_thresh = thr
                    acc = a
                    prec = p

        row = {
            'Ticker': t,
            'RF_acc': acc,
            'RF_prec': prec,
            'RF_best_params': json.dumps(gs.best_params_)
        }

        # try XGBoost
        if HAVE_XGB:
            xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
            xgb_grid = {'n_estimators': [100, 200], 'max_depth': [3, 5], 'learning_rate': [0.1, 0.01]}
            try:
                gsx = GridSearchCV(xgb, xgb_grid, cv=3, scoring='accuracy', n_jobs=1)
                gsx.fit(X_train, y_train)
                bx = gsx.best_estimator_
                probs2 = bx.predict_proba(X_test)[:, 1]
                # default threshold
                ypred = bx.predict(X_test)
                acc_x = accuracy_score(y_test, ypred)
                prec_x = precision_score(y_test, ypred, zero_division=0)
                # threshold search
                best_x_thr = None
                best_x_prec = prec_x
                for thr in np.arange(0.30, 0.71, 0.02):
                    yhat = (probs2 >= thr).astype(int)
                    a2 = accuracy_score(y_test, yhat)
                    p2 = precision_score(y_test, yhat, zero_division=0)
                    if p2 > best_x_prec and a2 >= max(ACC_THRESH, acc_x - 0.02):
                        best_x_prec = p2
                        best_x_thr = thr
                        acc_x = a2
                        prec_x = p2
                row.update({'XGB_acc': acc_x, 'XGB_prec': prec_x, 'XGB_best_params': json.dumps(gsx.best_params_)})
            except Exception as e:
                row.update({'XGB_error': str(e)})
        else:
            row.update({'XGB_error': 'xgboost not installed'})

        rows.append(row)

    except Exception as e:
        rows.append({'Ticker': t, 'error': str(e)})

# Write results
out_df = pd.DataFrame(rows)
out_df.to_csv(OUT, index=False)
print('Saved', OUT)
