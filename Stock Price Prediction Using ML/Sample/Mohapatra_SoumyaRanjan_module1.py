"""
Module 1: Data Loading, Preprocessing, and Feature Engineering
Contains: CustomCSVData, DataLoader (with caching), DataPreprocessor, FeatureEngineer
"""

import pandas as pd
import numpy as np
from datetime import datetime
import yfinance as yf
from sklearn.preprocessing import StandardScaler
import sys
import io
import os
import warnings
warnings.filterwarnings('ignore')

# BackTrader imports
try:
    import backtrader as bt
    from backtrader.feeds import GenericCSVData
except ImportError:
    pass


class CustomCSVData(GenericCSVData):
    """Custom CSV Data loader for BackTrader."""

    params = (
        ('dtformat', '%Y-%m-%d'),
        ('datetime', 0),
        ('open', 1),
        ('high', 2),
        ('low', 3),
        ('close', 4),
        ('volume', 5),
        ('openinterest', -1),
        ('adjclose', 6),
    )

    def __init__(self, **kwargs):
        super(CustomCSVData, self).__init__(**kwargs)


class DataLoader:
    """
    Handles downloading stock data from Yahoo Finance WITH CACHING.
    Checks stock_data/ folder first, loads if exists, downloads only if missing.
    """

    def __init__(self, start_date='2000-01-01', end_date='2021-11-12', cache_dir='stock_data'):
        self.start_date = start_date
        self.end_date = end_date
        self.cache_dir = cache_dir

        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

    def load_from_cache(self, ticker):
        """Try to load stock data from cache."""
        cache_path = os.path.join(self.cache_dir, f'{ticker.lower()}.csv')

        if os.path.exists(cache_path):
            try:
                df = pd.read_csv(cache_path)

                # Flatten multi-index columns
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                new_columns = []
                for col in df.columns:
                    if isinstance(col, tuple):
                        new_columns.append(col[0])
                    else:
                        new_columns.append(col)
                df.columns = new_columns

                if 'Date' in df.columns:
                    df['Date'] = pd.to_datetime(df['Date'])
                    df.sort_values('Date', ascending=True, inplace=True)
                    df.reset_index(drop=True, inplace=True)

                    if len(df) >= 100:
                        return df
            except:
                pass

        return None

    def save_to_cache(self, df, ticker):
        """Save downloaded data to cache."""
        try:
            cache_path = os.path.join(self.cache_dir, f'{ticker.lower()}.csv')
            df.to_csv(cache_path, index=False)
        except:
            pass

    def download_stock_data(self, ticker):
        """
        Download stock data for a single ticker.
        CHECKS CACHE FIRST - downloads only if data not in cache.
        """
        # STEP 1: Try cache first
        cached_data = self.load_from_cache(ticker)
        if cached_data is not None:
            return cached_data

        # STEP 2: Download if not cached
        try:
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()

            try:
                data = yf.download(ticker, start=self.start_date, end=self.end_date, progress=False)
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr

            if data.empty or len(data) < 100:
                return pd.DataFrame()

            # Flatten columns
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            new_columns = []
            for col in data.columns:
                if isinstance(col, tuple):
                    new_columns.append(col[0])
                else:
                    new_columns.append(col)
            data.columns = new_columns

            data.reset_index(inplace=True)

            if 'Date' not in data.columns:
                date_cols = [col for col in data.columns if 'date' in str(col).lower() or col == 'Datetime']
                if date_cols:
                    data.rename(columns={date_cols[0]: 'Date'}, inplace=True)

            if 'Date' in data.columns:
                data['Date'] = pd.to_datetime(data['Date'])
                data.sort_values('Date', ascending=True, inplace=True)
                data.reset_index(drop=True, inplace=True)

            # STEP 3: Save to cache
            if not data.empty:
                self.save_to_cache(data, ticker)

            return data

        except:
            return pd.DataFrame()

    def download_multiple_tickers(self, tickers):
        """Download data for multiple tickers with caching."""
        stock_data = {}
        for ticker in tickers:
            data = self.download_stock_data(ticker)
            if not data.empty:
                stock_data[ticker] = data
        return stock_data

    def load_tickers_from_csv(self, csv_path):
        """Load ticker symbols from CSV file."""
        try:
            df = pd.read_csv(csv_path)
            tickers = df.iloc[:, 0].tolist()
            tickers = [str(t).strip().upper() for t in tickers if pd.notna(t)]
            tickers = [t for t in tickers if t and len(t) <= 6 and t.replace('.', '').replace('-', '').isalnum()]
            return tickers
        except:
            return []

    def save_to_csv(self, data, ticker, output_dir='stock_data'):
        """Save stock data to CSV file."""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        output_path = os.path.join(output_dir, '{}.csv'.format(ticker.lower()))
        data.to_csv(output_path, index=False)


class DataPreprocessor:
    """Handles data cleaning, missing values, outlier removal, normalization."""

    def __init__(self):
        self.scaler = None
        self.numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume']

    def handle_missing_data(self, df, method='ffill'):
        """Fill missing data using forward fill."""
        df_filled = df.copy()
        if method == 'ffill':
            df_filled = df_filled.ffill().bfill()
        else:
            df_filled = df_filled.bfill().ffill()
        return df_filled

    def remove_outliers(self, df, columns=None, n_std=3):
        """Remove outliers using z-score method."""
        df_clean = df.copy()
        if columns is None:
            columns = [col for col in self.numeric_columns if col in df.columns]

        for col in columns:
            if col in df_clean.columns and df_clean[col].dtype in ['float64', 'int64']:
                mean = df_clean[col].mean()
                std = df_clean[col].std()
                z_scores = np.abs((df_clean[col] - mean) / std)
                df_clean = df_clean[z_scores < n_std]
        return df_clean

    def validate_data(self, df):
        """Validate data integrity."""
        df_valid = df.copy()
        df_valid['High'] = df_valid[['Open', 'High', 'Low', 'Close']].max(axis=1)
        df_valid['Low'] = df_valid[['Open', 'High', 'Low', 'Close']].min(axis=1)
        return df_valid

    def normalize_data(self, df, columns=None, fit_scaler=True):
        """Normalize numerical columns using StandardScaler."""
        df_norm = df.copy()
        if columns is None:
            columns = [col for col in self.numeric_columns if col in df.columns]

        if fit_scaler:
            self.scaler = StandardScaler()
            df_norm[columns] = self.scaler.fit_transform(df_norm[columns])
        else:
            if self.scaler is not None:
                df_norm[columns] = self.scaler.transform(df_norm[columns])
        return df_norm

    def preprocess_pipeline(self, df, normalize=True, fit_scaler=True):
        """Complete preprocessing pipeline."""
        df_processed = df.copy()
        df_processed = self.handle_missing_data(df_processed)
        df_processed = self.remove_outliers(df_processed)
        df_processed = self.validate_data(df_processed)
        if normalize:
            df_processed = self.normalize_data(df_processed, fit_scaler=fit_scaler)
        return df_processed


class FeatureEngineer:
    """Creates technical indicators and features."""

    def __init__(self):
        pass

    def add_moving_averages(self, df, windows=[5, 10, 20, 50, 200]):
        df_features = df.copy()
        for window in windows:
            df_features['SMA_{}'.format(window)] = df_features['Close'].rolling(window=window).mean()
        return df_features

    def add_exponential_moving_averages(self, df, spans=[12, 26]):
        df_features = df.copy()
        for span in spans:
            df_features['EMA_{}'.format(span)] = df_features['Close'].ewm(span=span, adjust=False).mean()
        return df_features

    def add_rsi(self, df, period=14):
        df_features = df.copy()
        delta = df_features['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        df_features['RSI_{}'.format(period)] = 100 - (100 / (1 + rs))
        return df_features

    def add_macd(self, df, fast=12, slow=26, signal=9):
        df_features = df.copy()
        ema_fast = df_features['Close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df_features['Close'].ewm(span=slow, adjust=False).mean()
        df_features['MACD'] = ema_fast - ema_slow
        df_features['MACD_Signal'] = df_features['MACD'].ewm(span=signal, adjust=False).mean()
        df_features['MACD_Hist'] = df_features['MACD'] - df_features['MACD_Signal']
        return df_features

    def add_bollinger_bands(self, df, window=20, num_std=2):
        df_features = df.copy()
        df_features['BB_Middle'] = df_features['Close'].rolling(window=window).mean()
        rolling_std = df_features['Close'].rolling(window=window).std()
        df_features['BB_Upper'] = df_features['BB_Middle'] + (rolling_std * num_std)
        df_features['BB_Lower'] = df_features['BB_Middle'] - (rolling_std * num_std)
        df_features['BB_Width'] = df_features['BB_Upper'] - df_features['BB_Lower']
        return df_features

    def add_volatility(self, df, window=20):
        df_features = df.copy()
        returns = df_features['Close'].pct_change()
        df_features['Volatility_{}'.format(window)] = returns.rolling(window=window).std()
        return df_features

    def add_volume_features(self, df, windows=[5, 20]):
        df_features = df.copy()
        for window in windows:
            df_features['Volume_MA_{}'.format(window)] = df_features['Volume'].rolling(window=window).mean()
            df_features['Volume_Ratio_{}'.format(window)] = (
                df_features['Volume'] / df_features['Volume_MA_{}'.format(window)]
            )
        return df_features

    def add_price_changes(self, df, periods=[1, 5, 10]):
        df_features = df.copy()
        for period in periods:
            df_features['Return_{}'.format(period)] = df_features['Close'].pct_change(periods=period)
        return df_features

    def add_momentum(self, df, period=10):
        df_features = df.copy()
        df_features['Momentum_{}'.format(period)] = df_features['Close'].diff(periods=period)
        return df_features

    def add_target_variable(self, df, periods_ahead=1):
        df_target = df.copy()
        df_target['Future_Return'] = df_target['Close'].pct_change(periods=periods_ahead).shift(-periods_ahead)
        df_target['Target'] = (df_target['Future_Return'] > 0).astype(int)
        return df_target

    def create_all_features(self, df):
        """Complete feature engineering pipeline."""
        df_features = df.copy()

        # Flatten columns
        if isinstance(df_features.columns, pd.MultiIndex):
            df_features.columns = df_features.columns.get_level_values(0)

        new_columns = []
        for col in df_features.columns:
            if isinstance(col, tuple):
                new_columns.append(col[0])
            else:
                new_columns.append(col)
        df_features.columns = new_columns

        df_features = self.add_moving_averages(df_features, windows=[5, 10, 20, 50, 200])
        df_features = self.add_exponential_moving_averages(df_features, spans=[12, 26])
        df_features = self.add_rsi(df_features, period=14)
        df_features = self.add_macd(df_features)
        df_features = self.add_bollinger_bands(df_features)
        df_features = self.add_volatility(df_features, window=20)
        df_features = self.add_volume_features(df_features)
        df_features = self.add_price_changes(df_features, periods=[1, 5, 10])
        df_features = self.add_momentum(df_features, period=10)
        df_features = self.add_target_variable(df_features, periods_ahead=1)
        df_features = df_features.dropna()

        return df_features