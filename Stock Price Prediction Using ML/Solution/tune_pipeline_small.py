"""Tune small universe using project's feature pipeline and model classes.
Skips WBA and HIBB.
Saves results to tuned_pipeline_results.csv
"""
import os
import pandas as pd
import numpy as np
from Mohapatra_SoumyaRanjan_module1 import DataPreprocessor, FeatureEngineer, DataLoader
from Mohapatra_SoumyaRanjan_module2 import HyperparameterTuner, ModelEvaluator, DataSplitter, MLModelTrainer

ROOT = os.path.dirname(__file__)
STOCK_DIR = os.path.join(ROOT, 'stock_data')
SMALL_RESULTS = os.path.join(ROOT, 'small_universe_results.csv')
OUT_CSV = os.path.join(ROOT, 'tuned_pipeline_results.csv')
SKIP = {'WBA', 'HIBB'}

# pick tickers from small_universe_results.csv
if os.path.exists(SMALL_RESULTS):
    prev = pd.read_csv(SMALL_RESULTS)
    tickers = sorted(prev['Ticker'].unique())
else:
    tickers = ['FIX','TSLA','CNP','DLTR','WMS','HAS','RHI','TGT','WBA','HIBB']

tickers = [t for t in tickers if t not in SKIP]

pre = DataPreprocessor()
fe = FeatureEngineer()
splitter = DataSplitter(train_ratio=0.6)
evaluator = ModelEvaluator()

rows = []

for t in tickers:
    print('Processing', t)
    csv_candidates = [
        os.path.join(STOCK_DIR, f"{t.lower()}.csv"),
        os.path.join(STOCK_DIR, f"{t}.csv")
    ]
    path = next((p for p in csv_candidates if os.path.exists(p)), None)
    if path is None:
        rows.append({'Ticker': t, 'error': 'CSV not found'})
        continue

    try:
        df_raw = pd.read_csv(path, parse_dates=['Date'])
    except Exception as e:
        rows.append({'Ticker': t, 'error': f'read error: {e}'})
        continue

    try:
        df_proc = pre.preprocess_pipeline(df_raw, normalize=False)
        df_feat = fe.create_all_features(df_proc)
    except Exception as e:
        rows.append({'Ticker': t, 'error': f'feature error: {e}'})
        continue

    if 'Target' not in df_feat.columns or len(df_feat) < 50:
        rows.append({'Ticker': t, 'error': 'insufficient data or missing Target'})
        continue

    X_train, X_test, y_train, y_test, _, _ = splitter.split_data(df_feat)

    # RF grid search (small cv)
    tuner = HyperparameterTuner(model_type='random_forest', cv=3, random_state=42)
    # smaller grid for speed
    param_grid = {'n_estimators': [50,100], 'max_depth': [5,10,None], 'min_samples_split':[2,5]}
    try:
        best = tuner.tune_parameters(X_train, y_train, param_grid=param_grid, scoring='precision', n_jobs=1)
        best_model = tuner.get_best_model()
        # ensure trained flag
        trainer = MLModelTrainer(model_type='random_forest')
        trainer.model = best_model
        trainer.is_trained = True

        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test) if hasattr(best_model, 'predict_proba') else None
        metrics = evaluator.evaluate(y_test, y_pred, y_proba)
        rf_acc = metrics['accuracy']
        rf_prec = metrics['precision']
    except Exception as e:
        rf_acc = None; rf_prec = None; best = str(e)

    # try xgboost
    try:
        import xgboost as xgb
        xgb_clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        xgb_clf.fit(X_train, y_train)
        y_x = xgb_clf.predict(X_test)
        y_x_p = xgb_clf.predict_proba(X_test) if hasattr(xgb_clf, 'predict_proba') else None
        xgb_acc = float(accuracy_score(y_test, y_x))
        xgb_prec = float(precision_score(y_test, y_x, zero_division=0))
    except Exception as e:
        xgb_acc = None; xgb_prec = None; xgb_err = str(e)

    row = {'Ticker': t, 'RF_acc': rf_acc, 'RF_prec': rf_prec, 'RF_best_params': str(best), 'XGB_acc': xgb_acc, 'XGB_prec': xgb_prec}
    rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

print('Saved', OUT_CSV)
