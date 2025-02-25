import yfinance as yf
import logging

import data_quality_features

data_quality_feature = data_quality_features()

def fetch_data(symbol):
    """
    Fetch historical stock data for the given symbol.
    
    Args:
        symbol (str): Stock ticker symbol (e.g., "^NSEI" for Nifty 50)
    
    Returns:
        pd.DataFrame: Historical data with OHLC (Open, High, Low, Close)
    """
    data = yf.download(symbol, period='1y', interval='1d')
    return data


import pandas as pd
import talib as ta

def prepare_features(data):
    """
    Prepare features and target from the historical stock data.
    
    Args:
        data (pd.DataFrame): Historical stock data with OHLC
    
    Returns:
        X (pd.DataFrame): Feature set
        y (pd.Series): Target values (e.g., next day's price direction)
    """
    close_prices = data['Close'].values.flatten()
    
    # Calculate some technical indicators (e.g., moving averages, RSI)
    data['SMA_50'] = ta.SMA(close_prices, timeperiod=50)
    data['SMA_200'] = ta.SMA(close_prices, timeperiod=200)
    data['RSI'] = ta.RSI(close_prices, timeperiod=14)
    
    # Create target: 1 if price goes up the next day, else 0
    data['Target'] = (data['Close'].shift(-1) > data['Close']).astype(int)
    
    # Drop rows with missing values
    data = data.dropna()
    
    # Define features and target
    X = data[['SMA_50', 'SMA_200', 'RSI']]
    y = data['Target']
    
    return X, y

# Function to fetch historical data
def fetch_historical_data(symbol, period="1y", interval="1d"):
    try:
        logging.info(f"Fetching historical data for {symbol} with {period} and interval {interval}.")
        data = yf.download(symbol, period=period, interval=interval)  # Use 1d interval
        if data.empty or len(data) < 20:
            logging.warning(f"Not enough data fetched for {symbol}.")
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = data_quality_feature.add_technical_indicators(data)  # Add indicators to the data
        return data
    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return None