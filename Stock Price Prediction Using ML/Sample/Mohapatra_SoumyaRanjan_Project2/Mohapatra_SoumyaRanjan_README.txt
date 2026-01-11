================================================================================
ISYE 6767 - Project 2: Machine Learning Based Trading System
README FILE
================================================================================

Author: Soumya Ranjan Mohapatra
Course: ISYE 6767 - Design & Implementation of Systems
Semester: Fall 2025

================================================================================
PYTHON VERSION AND PACKAGE DEPENDENCIES
================================================================================

Python Version: 3.7.x or higher (compatible with Python 3.7, 3.8, 3.9, 3.10, 3.11)

Required Packages and Versions:
-------------------------------
- pandas >= 1.3.0
- numpy >= 1.21.0
- scikit-learn >= 0.24.0
- yfinance >= 0.1.70
- catboost >= 1.0.0
- backtrader >= 1.9.76
- quantstats >= 0.0.59

Optional Packages (for additional model support):
-------------------------------------------------
- xgboost >= 1.5.0
- lightgbm >= 3.3.0

================================================================================
INSTALLATION INSTRUCTIONS
================================================================================

Step 1: Ensure Python 3.7.x or higher is installed
---------------------------------------------------
Verify your Python version:
    python --version
    or
    python3 --version

Step 2: Install required packages
---------------------------------
Using pip:
    pip install pandas numpy scikit-learn yfinance catboost backtrader quantstats

Or install all at once:
    pip install pandas>=1.3.0 numpy>=1.21.0 scikit-learn>=0.24.0 yfinance>=0.1.70 catboost>=1.0.0 backtrader>=1.9.76 quantstats>=0.0.59

Optional (for additional models):
    pip install xgboost lightgbm

================================================================================
FILE STRUCTURE
================================================================================

Required Files:
---------------
- Mohapatra_SoumyaRanjan_project2.py   (Main execution file)
- Mohapatra_SoumyaRanjan_module1.py    (Data loading, preprocessing, features)
- Mohapatra_SoumyaRanjan_module2.py    (ML models and training)
- Mohapatra_SoumyaRanjan_module3.py    (Backtesting and reporting)
- tickers.csv                           (Small universe ticker list)
- tickers_nasd.csv                      (Large universe NASDAQ tickers)
- tickers_nyse.csv                      (Large universe NYSE tickers)

================================================================================
HOW TO COMPILE AND EXECUTE THE CODE
================================================================================

Step 1: Place all files in the same directory
----------------------------------------------
Ensure all Python files (.py) and ticker CSV files are in the same directory.

Step 2: Run the main project file
---------------------------------
Open a terminal/command prompt and navigate to the project directory:
    cd /path/to/project/directory

Execute the main script:
    python Mohapatra_SoumyaRanjan_project2.py

Or on systems where Python 3 is not default:
    python3 Mohapatra_SoumyaRanjan_project2.py

Step 3: Wait for execution to complete
--------------------------------------
- Small Universe processing: approximately 10-20 minutes
- Large Universe processing: approximately 30-60 minutes
- Total runtime depends on internet speed (for data download) and CPU

================================================================================
OUTPUT FILES GENERATED
================================================================================

After successful execution, the following CSV files will be created:

Small Universe Results:
-----------------------
- small_universe_results.csv    : ML model metrics (Accuracy, Precision, ROC-AUC, F1)
- small_universe_backtest.csv   : Backtest results (Returns, Sharpe, Drawdown, Win Rate)

Large Universe Results:
-----------------------
- large_universe_results.csv    : ML model performance for all tickers
- top_10_stocks_by_accuracy.csv : Top 10 stocks ranked by model accuracy
- top_10_stocks_by_precision.csv: Top 10 stocks ranked by model precision

Cached Data:
------------
- stock_data/                   : Folder containing downloaded stock data (cached)

================================================================================
NOTES
================================================================================

1. The code does not print any intermediate results to the console as per
   project requirements. All output is written to CSV files.

2. Stock data is cached in the stock_data/ directory to avoid repeated
   downloads on subsequent runs.

3. The models used are:
   - CatBoost (primary model)
   - HistGradientBoostingClassifier (secondary model, sklearn native)

4. Hyperparameter tuning uses TimeSeriesSplit cross-validation to prevent
   look-ahead bias.

5. The train/test split ratio is 60% training, 40% testing, using
   chronological ordering.

================================================================================
END OF README
================================================================================