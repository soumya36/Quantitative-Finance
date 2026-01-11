"""
Module 1: Data Loading, Preprocessing, and Feature Engineering
Contains: CustomCSVData, DataLoader, DataPreprocessor, FeatureEngineer
"""

import pandas as pd
import numpy as np
from datetime import datetime
import yfinance as yf
from sklearn.preprocessing import StandardScaler
import sys
import io
import warnings
warnings.filterwarnings('ignore')

# BackTrader imports
try:
    import backtrader as bt
    from backtrader.feeds import GenericCSVData
except ImportError:
    pass  # Will be handled in main


class CustomCSVData(GenericCSVData):
    """
    Custom CSV Data loader for BackTrader.
    Capable of loading 3 different CSV formats with customizable parameters.
    Derived from GenericCSVData class in BackTrader.

    Supports three formats:
    1. Standard Yahoo Finance format (Date, Open, High, Low, Close, Volume, Adj Close)
    2. Custom format with datetime index
    3. OHLCV format without adjusted close
    """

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
        """
        Initialize CustomCSVData with flexible column mapping.

        Args:
            **kwargs: Keyword arguments for column indices and date format
        """
        super(CustomCSVData, self).__init__(**kwargs)


class DataLoader:
    """
    Handles downloading stock data from Yahoo Finance.
    Downloads data for specified tickers and time period.
    """

    def __init__(self, start_date='2000-01-01', end_date='2021-11-12'):
        """
        Initialize DataLoader with date range.

        Args:
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
        """
        self.start_date = start_date
        self.end_date = end_date

    def download_stock_data(self, ticker):
        """
        Download stock data for a single ticker from Yahoo Finance.

        Args:
            ticker (str): Stock ticker symbol

        Returns:
            pd.DataFrame: Stock data with OHLCV columns
        """
        try:
            import sys
            import io

            # Suppress all output from yfinance
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()

            try:
                # Download data from Yahoo Finance
                data = yf.download(ticker, start=self.start_date, end=self.end_date, progress=False)
            finally:
                # Restore stdout and stderr
                sys.stdout = old_stdout
                sys.stderr = old_stderr

            # Check if data is empty or insufficient
            if data.empty or len(data) < 100:
                return pd.DataFrame()

            # AGGRESSIVE COLUMN FLATTENING
            # yfinance can create multi-index columns like ('Close', 'AAPL')
            # We need just 'Close'

            # Method 1: If MultiIndex, get first level
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            # Method 2: If individual columns are tuples, extract first element
            new_columns = []
            for col in data.columns:
                if isinstance(col, tuple):
                    new_columns.append(col[0])
                else:
                    new_columns.append(col)
            data.columns = new_columns

            # Reset index to make Date a column
            data.reset_index(inplace=True)

            # Make sure Date column name is clean
            if 'Date' not in data.columns:
                # The index name might be a tuple too
                date_cols = [col for col in data.columns if 'date' in str(col).lower() or col == 'Datetime']
                if date_cols:
                    data.rename(columns={date_cols[0]: 'Date'}, inplace=True)

            # Ensure consistent column names
            if 'Date' in data.columns:
                data['Date'] = pd.to_datetime(data['Date'])

            # Sort by date ascending
            if 'Date' in data.columns:
                data.sort_values('Date', ascending=True, inplace=True)
                data.reset_index(drop=True, inplace=True)

            return data

        except Exception as e:
            # Return empty dataframe if download fails
            return pd.DataFrame()

    def download_multiple_tickers(self, tickers):
        """
        Download data for multiple tickers.

        Args:
            tickers (list): List of ticker symbols

        Returns:
            dict: Dictionary with ticker as key and DataFrame as value
        """
        stock_data = {}

        for ticker in tickers:
            data = self.download_stock_data(ticker)
            if not data.empty:
                stock_data[ticker] = data

        return stock_data

    def load_tickers_from_csv(self, csv_path):
        """
        Load ticker symbols from CSV file.
        Handles both simple CSV (one ticker per line) and CSV with headers.

        Args:
            csv_path (str): Path to CSV file containing tickers

        Returns:
            list: List of ticker symbols
        """
        try:
            # First, try reading with header
            df = pd.read_csv(csv_path)

            # Get the first column (should contain tickers)
            tickers = df.iloc[:, 0].tolist()

            # Clean up the tickers - remove NaN, convert to strings, strip whitespace
            tickers = [str(t).strip().upper() for t in tickers if pd.notna(t)]

            # Remove any non-alphanumeric entries that might be headers or invalid
            # Valid tickers are usually 1-5 characters, alphanumeric
            tickers = [t for t in tickers if t and len(t) <= 6 and t.replace('.', '').replace('-', '').isalnum()]

            return tickers
        except Exception as e:
            return []

    def save_to_csv(self, data, ticker, output_dir='stock_data'):
        """
        Save stock data to CSV file.

        Args:
            data (pd.DataFrame): Stock data
            ticker (str): Ticker symbol
            output_dir (str): Output directory path
        """
        import os

        # Create directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Save to CSV
        output_path = os.path.join(output_dir, '{}.csv'.format(ticker.lower()))
        data.to_csv(output_path, index=False)


class DataPreprocessor:
    """
    Handles data cleaning, filling missing values, outlier removal, and normalization.
    """

    def __init__(self):
        """Initialize DataPreprocessor."""
        self.scaler = None
        self.numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume']

    def handle_missing_data(self, df, method='ffill'):
        """
        Fill missing data using forward fill or backward fill.
        Forward fill is preferred for time series to avoid look-ahead bias.

        Args:
            df (pd.DataFrame): Input dataframe
            method (str): 'ffill' for forward fill, 'bfill' for backward fill

        Returns:
            pd.DataFrame: DataFrame with missing values filled
        """
        df_filled = df.copy()

        # First forward fill, then backward fill for any remaining NaNs
        if method == 'ffill':
            df_filled = df_filled.ffill()
            df_filled = df_filled.bfill()
        else:
            df_filled = df_filled.bfill()
            df_filled = df_filled.ffill()

        return df_filled

    def remove_outliers(self, df, columns=None, n_std=3):
        """
        Remove outliers using standard deviation method.
        Values beyond n_std standard deviations are clipped.

        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to check for outliers
            n_std (float): Number of standard deviations for threshold

        Returns:
            pd.DataFrame: DataFrame with outliers handled
        """
        df_clean = df.copy()

        if columns is None:
            columns = self.numeric_columns

        for col in columns:
            if col in df_clean.columns:
                mean = df_clean[col].mean()
                std = df_clean[col].std()

                # Clip outliers
                lower_bound = mean - n_std * std
                upper_bound = mean + n_std * std

                # Apply clip directly - works across all pandas versions
                df_clean[col] = df_clean[col].values.clip(lower_bound, upper_bound)

        return df_clean

    def normalize_data(self, df, columns=None, fit=True):
        """
        Normalize data using StandardScaler.

        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to normalize
            fit (bool): Whether to fit the scaler (True for training data)

        Returns:
            pd.DataFrame: Normalized dataframe
        """
        df_norm = df.copy()

        if columns is None:
            columns = self.numeric_columns

        # Filter columns that exist in dataframe
        columns = [col for col in columns if col in df_norm.columns]

        if fit:
            self.scaler = StandardScaler()
            df_norm[columns] = self.scaler.fit_transform(df_norm[columns])
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call normalize_data with fit=True first.")
            df_norm[columns] = self.scaler.transform(df_norm[columns])

        return df_norm

    def preprocess_pipeline(self, df, normalize=False, fit_scaler=True):
        """
        Complete preprocessing pipeline: handle missing data -> remove outliers -> normalize.

        Args:
            df (pd.DataFrame): Input dataframe
            normalize (bool): Whether to normalize the data
            fit_scaler (bool): Whether to fit the scaler

        Returns:
            pd.DataFrame: Preprocessed dataframe
        """
        # Safety Step 0: Flatten any multi-index columns
        df_processed = df.copy()

        # If columns are MultiIndex, flatten them
        if isinstance(df_processed.columns, pd.MultiIndex):
            df_processed.columns = df_processed.columns.get_level_values(0)

        # If columns are tuples, extract first element
        new_columns = []
        for col in df_processed.columns:
            if isinstance(col, tuple):
                new_columns.append(col[0])
            else:
                new_columns.append(col)
        df_processed.columns = new_columns

        # Step 1: Handle missing data
        df_processed = self.handle_missing_data(df_processed, method='ffill')

        # Step 2: Remove outliers
        df_processed = self.remove_outliers(df_processed)

        # Step 3: Normalize if requested
        if normalize:
            df_processed = self.normalize_data(df_processed, fit=fit_scaler)

        return df_processed


class FeatureEngineer:
    """
    Creates features for machine learning models.
    Includes moving averages, technical indicators, and custom features.
    """

    def __init__(self):
        """Initialize FeatureEngineer."""
        pass

    def add_moving_averages(self, df, windows=[5, 10, 20, 50]):
        """
        Add simple moving averages with different window sizes.

        Args:
            df (pd.DataFrame): Input dataframe with 'Close' column
            windows (list): List of window sizes for moving averages

        Returns:
            pd.DataFrame: DataFrame with moving average features
        """
        df_features = df.copy()

        for window in windows:
            df_features['MA_{}'.format(window)] = df_features['Close'].rolling(window=window).mean()

        return df_features

    def add_exponential_moving_averages(self, df, spans=[12, 26]):
        """
        Add exponential moving averages (EMA).

        Args:
            df (pd.DataFrame): Input dataframe with 'Close' column
            spans (list): List of span values for EMA

        Returns:
            pd.DataFrame: DataFrame with EMA features
        """
        df_features = df.copy()

        for span in spans:
            df_features['EMA_{}'.format(span)] = df_features['Close'].ewm(span=span, adjust=False).mean()

        return df_features

    def add_rsi(self, df, period=14):
        """
        Add Relative Strength Index (RSI).
        RSI measures momentum and overbought/oversold conditions.

        Args:
            df (pd.DataFrame): Input dataframe with 'Close' column
            period (int): RSI period

        Returns:
            pd.DataFrame: DataFrame with RSI feature
        """
        df_features = df.copy()

        # Calculate price changes
        delta = df_features['Close'].diff()

        # Separate gains and losses
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        # Calculate RS and RSI
        rs = gain / loss
        df_features['RSI_{}'.format(period)] = 100 - (100 / (1 + rs))

        return df_features

    def add_macd(self, df, fast=12, slow=26, signal=9):
        """
        Add MACD (Moving Average Convergence Divergence) indicator.
        MACD shows relationship between two moving averages.

        Args:
            df (pd.DataFrame): Input dataframe with 'Close' column
            fast (int): Fast EMA period
            slow (int): Slow EMA period
            signal (int): Signal line period

        Returns:
            pd.DataFrame: DataFrame with MACD features
        """
        df_features = df.copy()

        # Calculate MACD
        ema_fast = df_features['Close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df_features['Close'].ewm(span=slow, adjust=False).mean()

        df_features['MACD'] = ema_fast - ema_slow
        df_features['MACD_Signal'] = df_features['MACD'].ewm(span=signal, adjust=False).mean()
        df_features['MACD_Hist'] = df_features['MACD'] - df_features['MACD_Signal']

        return df_features

    def add_bollinger_bands(self, df, window=20, num_std=2):
        """
        Add Bollinger Bands.
        Measures volatility and potential reversal points.

        Args:
            df (pd.DataFrame): Input dataframe with 'Close' column
            window (int): Moving average window
            num_std (float): Number of standard deviations

        Returns:
            pd.DataFrame: DataFrame with Bollinger Band features
        """
        df_features = df.copy()

        # Calculate middle band (SMA)
        df_features['BB_Middle'] = df_features['Close'].rolling(window=window).mean()

        # Calculate standard deviation
        rolling_std = df_features['Close'].rolling(window=window).std()

        # Calculate upper and lower bands
        df_features['BB_Upper'] = df_features['BB_Middle'] + (rolling_std * num_std)
        df_features['BB_Lower'] = df_features['BB_Middle'] - (rolling_std * num_std)

        # Band width (volatility measure)
        df_features['BB_Width'] = df_features['BB_Upper'] - df_features['BB_Lower']

        return df_features

    def add_volatility(self, df, window=20):
        """
        Add historical volatility measure.

        Args:
            df (pd.DataFrame): Input dataframe with 'Close' column
            window (int): Rolling window for volatility calculation

        Returns:
            pd.DataFrame: DataFrame with volatility feature
        """
        df_features = df.copy()

        # Calculate returns
        returns = df_features['Close'].pct_change()

        # Calculate rolling standard deviation of returns
        df_features['Volatility_{}'.format(window)] = returns.rolling(window=window).std()

        return df_features

    def add_volume_features(self, df, windows=[5, 20]):
        """
        Add volume-based features.

        Args:
            df (pd.DataFrame): Input dataframe with 'Volume' column
            windows (list): List of window sizes

        Returns:
            pd.DataFrame: DataFrame with volume features
        """
        df_features = df.copy()

        for window in windows:
            # Volume moving average
            df_features['Volume_MA_{}'.format(window)] = df_features['Volume'].rolling(window=window).mean()

            # Volume ratio (current volume / average volume)
            df_features['Volume_Ratio_{}'.format(window)] = (
                df_features['Volume'] / df_features['Volume_MA_{}'.format(window)]
            )

        return df_features

    def add_price_changes(self, df, periods=[1, 5, 10]):
        """
        Add price change features (returns).

        Args:
            df (pd.DataFrame): Input dataframe with 'Close' column
            periods (list): List of periods for calculating returns

        Returns:
            pd.DataFrame: DataFrame with price change features
        """
        df_features = df.copy()

        for period in periods:
            df_features['Return_{}'.format(period)] = df_features['Close'].pct_change(periods=period)

        return df_features

    def add_momentum(self, df, period=10):
        """
        Add momentum indicator (rate of change).

        Args:
            df (pd.DataFrame): Input dataframe with 'Close' column
            period (int): Momentum period

        Returns:
            pd.DataFrame: DataFrame with momentum feature
        """
        df_features = df.copy()

        df_features['Momentum_{}'.format(period)] = df_features['Close'].diff(periods=period)

        return df_features

    def add_target_variable(self, df, periods_ahead=1):
        """
        Add target variable (binary: 1 if price goes up, 0 if down).

        Args:
            df (pd.DataFrame): Input dataframe with 'Close' column
            periods_ahead (int): Number of periods ahead to predict

        Returns:
            pd.DataFrame: DataFrame with target variable
        """
        df_target = df.copy()

        # Calculate future return
        df_target['Future_Return'] = df_target['Close'].pct_change(periods=periods_ahead).shift(-periods_ahead)

        # Binary target: 1 if price goes up, 0 if down
        df_target['Target'] = (df_target['Future_Return'] > 0).astype(int)

        return df_target

    def create_all_features(self, df):
        """
        Create all features using the complete feature engineering pipeline.

        Args:
            df (pd.DataFrame): Input dataframe with OHLCV data

        Returns:
            pd.DataFrame: DataFrame with all features
        """
        df_features = df.copy()

        # Safety Step: Flatten any multi-index columns BEFORE feature engineering
        if isinstance(df_features.columns, pd.MultiIndex):
            df_features.columns = df_features.columns.get_level_values(0)

        # If columns are tuples, extract first element
        new_columns = []
        for col in df_features.columns:
            if isinstance(col, tuple):
                new_columns.append(col[0])
            else:
                new_columns.append(col)
        df_features.columns = new_columns

        # Moving averages
        df_features = self.add_moving_averages(df_features, windows=[5, 10, 20, 50, 200])

        # Exponential moving averages
        df_features = self.add_exponential_moving_averages(df_features, spans=[12, 26])

        # RSI
        df_features = self.add_rsi(df_features, period=14)

        # MACD
        df_features = self.add_macd(df_features)

        # Bollinger Bands
        df_features = self.add_bollinger_bands(df_features)

        # Volatility
        df_features = self.add_volatility(df_features, window=20)

        # Volume features
        df_features = self.add_volume_features(df_features)

        # Price changes
        df_features = self.add_price_changes(df_features, periods=[1, 5, 10])

        # Momentum
        df_features = self.add_momentum(df_features, period=10)

        # Target variable
        df_features = self.add_target_variable(df_features, periods_ahead=1)

        # Drop rows with NaN values (from rolling calculations)
        df_features = df_features.dropna()

        return df_features