import yfinance as yf
import talib
import pandas as pd
import joblib
import datetime
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Function to calculate MACD
def calculate_macd(data, fastperiod=12, slowperiod=26, signalperiod=9):
    try:
        close_prices = data['Close'].values  # Ensure it's a NumPy array
        macd, macdsignal, macdhist = talib.MACD(close_prices, fastperiod, slowperiod, signalperiod)
        return macd, macdsignal, macdhist
    except Exception as e:
        logging.error(f"Error in MACD calculation: {e}")
        return None, None, None

# Function to calculate RSI
def calculate_rsi(data, period=14):
    try:
        close_prices = data['Close'].values  # Ensure it's a NumPy array
        rsi = talib.RSI(close_prices, timeperiod=period)
        return rsi
    except Exception as e:
        logging.error(f"Error in RSI calculation: {e}")
        return None

# Function to calculate Support and Resistance
def calculate_support_resistance(data, window=20):
    try:
        support = data['Low'].rolling(window=window).min()
        resistance = data['High'].rolling(window=window).max()
        return support, resistance
    except Exception as e:
        logging.error(f"Error in Support/Resistance calculation: {e}")
        return None, None

# Function to calculate Bollinger Bands
def calculate_bollinger_bands(data, window=20, num_std_dev=2):
    try:
        close_prices = data['Close'].values  # Ensure it's a NumPy array
        sma = talib.SMA(close_prices, timeperiod=window)
        stddev = talib.STDDEV(close_prices, timeperiod=window)
        upper_band = sma + num_std_dev * stddev
        lower_band = sma - num_std_dev * stddev
        return upper_band, sma, lower_band
    except Exception as e:
        logging.error(f"Error in Bollinger Bands calculation: {e}")
        return None, None, None

# Function to calculate candlestick patterns
def calculate_candlestick_patterns(data):
    patterns = [
        ('CDL2CROWS', talib.CDL2CROWS),
        ('CDL3BLACKCROWS', talib.CDL3BLACKCROWS),
        ('CDL3INSIDE', talib.CDL3INSIDE),
        ('CDL3LINESTRIKE', talib.CDL3LINESTRIKE),
        # Add more candlestick patterns as needed
    ]

    for name, func in patterns:
        try:
            data[name] = func(data['Open'], data['High'], data['Low'], data['Close'])
        except Exception as e:
            logging.error(f"Error calculating {name}: {e}")
            data[name] = 0  # Default value if calculation fails

    return data

# Function to prepare features
def prepare_features(data):
    required_features = [
        'Close', 'High', 'Low', 'Open', 'Volume',
        'MACD', 'Signal', 'Histogram', 'RSI', 'Support', 'Resistance',
        'UpperBand', 'MiddleBand', 'LowerBand',
        'CDL2CROWS', 'CDL3BLACKCROWS', 'CDL3INSIDE', 'CDL3LINESTRIKE',
        'AvgVolume',
    ]

    for feature in required_features:
        if feature not in data.columns:
            logging.warning(f"Feature {feature} is missing. Adding default value (0).")
            data[feature] = 0  # Default value for missing features

    return data

# Function to fetch real-time data and calculate indicators
def fetch_real_time_data(symbol):
    try:
        logging.info(f"Fetching real-time data for {symbol}.")
        data = yf.download(symbol, period="1d", interval="1m")

        if data.empty or len(data) < 20:
            logging.warning(f"Not enough data fetched for {symbol}.")
            return None

        logging.info(f"Fetched data:\n{data.head()}")

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = [col[0] for col in data.columns]
            logging.info(f"Flattened column names: {data.columns}")

        # Add indicators
        try:
            macd, macdsignal, macdhist = calculate_macd(data)
            rsi = calculate_rsi(data)
            support, resistance = calculate_support_resistance(data)
            upper_band, middle_band, lower_band = calculate_bollinger_bands(data)

            data['MACD'] = macd
            data['Signal'] = macdsignal
            data['Histogram'] = macdhist
            data['RSI'] = rsi
            data['Support'] = support
            data['Resistance'] = resistance
            data['UpperBand'] = upper_band
            data['MiddleBand'] = middle_band
            data['LowerBand'] = lower_band

            data = data.dropna()  # Drop rows with NaN values
            logging.info(f"Processed data:\n{data.head()}")

        except Exception as e:
            logging.error(f"Error adding indicators: {e}")
            return None

        return data

    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return None

# Function to prepare data for prediction
def prepare_data_for_prediction(symbol, model):
    # Fetch real-time data
    data = fetch_real_time_data(symbol)
    if data is None:
        logging.error(f"Failed to fetch real-time data for {symbol}.")
        return None
    # Fetch expected feature names from the model
    try:
        required_features = model.feature_names_in_  # Retrieve expected feature names
    except AttributeError:
        logging.warning("Model does not have `feature_names_in_`. Using default feature list.")
        required_features = [
            'MACD', 'Signal', 'Histogram', 'RSI', 'Support', 'Resistance',
            'UpperBand', 'MiddleBand', 'LowerBand', 'AvgVolume',
            'CDL2CROWS', 'CDL3BLACKCROWS', 'CDL3INSIDE', 'CDL3LINESTRIKE',
        ]

    # Add missing features with default values
    for feature in required_features:
        if feature not in data.columns:
            logging.warning(f"Feature {feature} missing. Adding default value (0).")
            data[feature] = 0

    # Select the last row of data for prediction
    X = data[required_features].tail(1)
    if X.empty:
        logging.error("No valid data available for prediction.")
        return None

    return X

# Function to make a prediction and suggestion
def make_prediction_and_suggestion(model, symbol):
    X = prepare_data_for_prediction(symbol, model)
    if X is not None:
        try:
            prediction = model.predict(X)
            suggestion = 'Buy' if prediction == 1 else 'Sell' if prediction == 0 else 'Do Nothing'
            logging.info(f"Prediction: {suggestion} - Time: {datetime.datetime.now()}")
        except Exception as e:
            logging.error(f"Prediction error: {e}")
    else:
        logging.error("Failed to prepare data for prediction.")

# Example usage
symbol = "^NSEI"  # NIFTY index symbol on Yahoo Finance
model_filename = 'nifty_prediction_model.pkl'

if os.path.exists(model_filename):
    model = joblib.load(model_filename)
    logging.info("Model loaded successfully!")
else:
    logging.error("Model not found. Please train the model first.")

make_prediction_and_suggestion(model, symbol)
