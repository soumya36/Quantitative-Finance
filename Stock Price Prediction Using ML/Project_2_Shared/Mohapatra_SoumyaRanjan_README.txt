Project: ISYE 6767 - Interim Project 2
Author: Soumya Ranjan Mohapatra (Mohapatra_SoumyaRanjan)

Overview
--------
This repository implements a machine-learning-based stock prediction and backtesting pipeline.
Key components:
- `Mohapatra_SoumyaRanjan_module1.py`: Data loading, preprocessing, and feature engineering (CustomCSVData, DataLoader, DataPreprocessor, FeatureEngineer).
- `Mohapatra_SoumyaRanjan_module2.py`: ML training, hyperparameter tuning, and evaluation (MLModelTrainer, HyperparameterTuner, ModelEvaluator, ModelPipeline).
- `Mohapatra_SoumyaRanjan_module3.py`: Backtrader strategy and backtest runner (MLStrategy, BacktestRunner, ReportGenerator).
- `Mohapatra_SoumyaRanjan_project2.py`: Main orchestrator to run small/large universes, train models, run backtests, and save reports.

How to run (recommended)
------------------------
1. Activate the project's virtual environment (if not active):

```bash
# macOS / zsh
source .venv/bin/activate
```

2. Run the main script (this runs small and large universes and generates CSV reports):

```bash
python Mohapatra_SoumyaRanjan_project2.py
```

3. For focused diagnostics / single-ticker backtest, use the provided helper:

```bash
python diagnose_trade_execution.py
```

Notes on dependencies
---------------------
The project expects a Python virtualenv with commonly used packages: pandas, numpy, scikit-learn, backtrader, yfinance. The workspace used during development had Python 3.13.7 in `.venv`.

Key implementation details & diagnostics
--------------------------------------
- Feature engineering: Moving averages, EMA, RSI, MACD, Bollinger Bands, volatility, volume features, returns, momentum, and a binary `Target` (1 if future return > 0).
- Models: RandomForest and SVM are implemented. `ModelPipeline` supports optional hyperparameter tuning via `HyperparameterTuner` (GridSearchCV). For speed, the main runner disables tuning by default.
- Backtesting: `MLStrategy` precomputes predictions from the feature DataFrame and matches predictions to BackTrader bar dates. Analyzers attached: Returns, SharpeRatio, DrawDown, TradeAnalyzer.

Diagnostic performed during grading prep
--------------------------------------
- Found that in some runs the strategy computed size as zero (int(cash/price) could be 0 for small cash or NaN price), which led to no orders executed.
- Added defensive guard in `MLStrategy.next()` to avoid submitting zero-size orders and to fallback to a minimal size=1 when cash permits.
- Added `diagnose_trade_execution.py` to force fixed-size buys and print order objects; used to confirm orders submit and execute properly.

Submission notes
----------------
- This README is included as `Mohapatra_SoumyaRanjan_README.txt`. If the submission requires renaming to `LastName_FirstName_README.txt`, provide the desired string and I will add a copy with that name.
- Before final submission, consider:
  - Turning off verbose debug prints in `project2.py` and `module3.py` (leave `verbose` flags available for debugging).
  - Packaging reports in a ZIP and including final run outputs: `small_universe_results.csv`, `large_universe_results.csv`, `top_10_by_sharpe.csv`, `top_10_by_drawdown.csv`, and any generated HTML reports in `reports/`.

Contact / Extra
----------------
If you want, I can:
- Create `LastName_FirstName_README.txt` (please provide the exact LastName_FirstName string).
- Remove or gate debug prints before submission.
- Produce a small submission ZIP with required files.
