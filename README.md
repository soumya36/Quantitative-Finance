# Quantitative Finance & Computational Modeling Projects

This repository contains a collection of **advanced quantitative finance projects** focused on **market microstructure, asset pricing, risk modeling, machine learning, and systematic trading strategies**.

The projects emphasize **end-to-end workflows**:  
data construction → feature engineering → modeling → validation → economic interpretation.

They span **equities, fixed income, credit risk, derivatives, prediction markets, and crypto assets**, using both **classical financial models** and **modern machine learning / deep learning techniques**.

---

## 📂 Project Portfolio

### 1. Predicting Stock Price Jumps (ML)
- Binary classification of large stock price jumps (>10%)
- Models: Logistic Regression, LASSO, Ridge, KNN, Gradient Boosted Trees
- Rolling and fixed out-of-sample evaluation
- ROC, AUC, KS statistics and economic interpretation

---

### 2. Predicting Corporate Defaults (Hazard & ML Models)
- One-year-ahead bankruptcy prediction
- Logistic regression, LASSO/Ridge, Random Forests, Survival Models
- CRSP–COMPUSTAT merged panel data
- Focus on early-warning signals and credit risk interpretation

---

### 3. Estimating Neural Beta (Equities)
- Multilayer Perceptron (MLP) estimation of time-varying beta
- Comparison with traditional CAPM beta
- Hyper-parameter tuning and validation
- Industry-level beta dynamics and portfolio sorting

---

### 4. Neural Beta for Crypto & Cross-Asset Markets
- Extension of neural beta to cryptocurrencies
- Cross-asset exposures: equities, fiat, gold, energy
- Time-varying and regime-dependent beta behavior
- Empirical study of crypto risk-return structure

---

### 5. Loan Spread Pricing using Machine Learning
- Pricing corporate loan spreads using Dealscan data
- Feature engineering across loans, fundamentals, market and macro data
- Neural networks with auxiliary tasks
- Economic interpretation of credit spreads

---

### 6. Prediction Markets & Asset Prices
- Analysis of prediction markets (Kalshi / Polymarket)
- Price dynamics, implied probabilities, and liquidity
- Lead-lag relationships with underlying financial markets
- ML benchmarking and time-series analysis

---

### 7. Dynamic Delta Hedging of Options
- Black-Scholes-based delta hedging simulation
- Real market option data validation
- Hedging error analysis and P&L attribution
- Object-oriented implementation of option pricing models

---

### 8. Machine Learning Trading Strategies & Backtesting
- Stock return prediction using ML classifiers
- Feature engineering with technical indicators
- Strategy backtesting using BackTrader
- Performance evaluation: Sharpe, drawdown, precision

---

### 9. Statistical Arbitrage in Crypto Markets
- Implementation of PCA-based stat-arb strategy
- Eigen-portfolio construction (Avellaneda–Lee framework)
- Mean-reversion modeling and signal generation
- Strategy performance: Sharpe ratio and drawdowns

---

## 🧠 Core Themes
- Market microstructure & asset pricing
- Feature engineering for financial ML
- Risk modeling (equity, credit, derivatives)
- Time-varying and nonlinear factor exposures
- Out-of-sample validation and economic reasoning

---

## 🛠️ Tools & Technologies
- **Python**: NumPy, Pandas, Polars, SciPy, scikit-learn
- **Deep Learning**: PyTorch
- **Visualization**: Matplotlib, Seaborn
- **Backtesting**: BackTrader, PyFolio, QuantStats
- **Financial Data**: CRSP, COMPUSTAT, Dealscan, FRED, SIFMA

---

## 📁 Repository Structure
```text
project_name/
├── data/              # Raw and processed datasets (not included)
├── notebooks/         # Research and exploratory analysis
├── src/               # Core models and reusable components
├── results/           # Plots, tables, outputs
└── README.md          # Project-specific documentation
