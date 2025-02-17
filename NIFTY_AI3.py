import yfinance as yf
import talib
import pandas as pd
import joblib
import datetime
import time
import os
import logging
from sklearn.ensemble import RandomForestClassifier

# Setup logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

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

# Function to add technical indicators to data
def add_technical_indicators(data):
    try:
        macd, macdsignal, macdhist = calculate_macd(data)
        rsi = calculate_rsi(data)
        data['MACD'] = macd
        data['Signal'] = macdsignal
        data['Histogram'] = macdhist
        data['RSI'] = rsi
        data['AvgVolume'] = data['Volume'].rolling(window=14).mean()
        data['CDL2CROWS'] = talib.CDL2CROWS(data['Open'], data['High'], data['Low'], data['Close'])
        data['CDL3BLACKCROWS'] = talib.CDL3BLACKCROWS(data['Open'], data['High'], data['Low'], data['Close'])
        data = data.dropna()  # Remove rows with NaN values
        return data
    except Exception as e:
        logging.error(f"Error adding technical indicators: {e}")
        return None

# Function to fetch real-time data
def fetch_real_time_data(symbol, period="1d"):
    try:
        logging.info(f"Fetching real-time data for {symbol}.")
        data = yf.download(symbol, period=period, interval="1m")
        if data.empty or len(data) < 20:
            logging.warning(f"Not enough data fetched for {symbol}.")
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = add_technical_indicators(data)
        return data
    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return None

# Function to prepare data for prediction
def prepare_data_for_prediction(symbol, model):
    data = fetch_real_time_data(symbol)
    if data is None:
        logging.error(f"Failed to fetch real-time data for {symbol}.")
        return None
    required_features = model.feature_names_in_  # Retrieve expected feature names
    for feature in required_features:
        if feature not in data.columns:
            logging.warning(f"Feature {feature} missing. Adding default value (0).")
            data[feature] = 0
    X = data[required_features].tail(1)
    if X.empty:
        logging.error("No valid data available for prediction.")
        return None
    return X

# Function to predict the action (Buy, Sell, Do Nothing)
def predict_and_assess_risk(model, symbol):
    data = fetch_real_time_data(symbol)
    X = prepare_data_for_prediction(symbol, model)
    if X is not None:
        try:
            prediction = model.predict(X)
            suggestion = 'Buy' if prediction == 1 else 'Sell' if prediction == 0 else 'Do Nothing'
            risk_level = assess_risk(data)
            logging.info(f"Prediction: {suggestion}, Risk: {risk_level} - Time: {datetime.datetime.now()}")
            return suggestion, risk_level
        except Exception as e:
            logging.error(f"Prediction error: {e}")
    else:
        logging.error("No valid data available for prediction.")
    return None, None

# Function to assess risk based on the current data (simple example)
def assess_risk(data):
    volatility = data['Close'].std()
    if volatility > 2:
        return "High"
    elif volatility > 1:
        return "Medium"
    else:
        return "Low"

# Function to retrain and update the model with new data
def retrain_and_update_model(model, symbol):
    data = fetch_real_time_data(symbol, period="1d")
    if data is None:
        logging.error("Failed to fetch data for retraining.")
        return model
    X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'CDL2CROWS', 'CDL3BLACKCROWS']]
    y = (data['Close'].shift(-1) > data['Close']).astype(int)
    model.fit(X, y)
    joblib.dump(model, 'updated_model.pkl')
    logging.info("Model updated and saved as 'updated_model.pkl'")
    return model

def make_decision_and_update(symbol, model):
    suggestion, risk_level = predict_and_assess_risk(model, symbol)
    if suggestion is None or risk_level is None:
        return model
    logging.info(f"Suggestion: {suggestion} - Risk Level: {risk_level}")

    # Example logic for incorrect predictions
    data = fetch_real_time_data(symbol)
    if data is not None and len(data) > 1:
        # Compare the last price to the next price (shifted)
        actual_outcome = 'Buy' if data['Close'].iloc[-1] < data['Close'].iloc[-2] else 'Sell'
        if suggestion != actual_outcome:  # Wrong prediction
            logging.error("Prediction was wrong. Retraining model.")
            model = retrain_and_update_model(model, symbol)
    return model


# Continuous prediction loop
def continuous_prediction(symbol, model):
    while True:
        model = make_decision_and_update(symbol, model)
        time.sleep(60)

# Example usage
symbol = "^NSEI"  # NIFTY index symbol on Yahoo Finance
model_filename = 'updated_model.pkl'

if os.path.exists(model_filename):
    model = joblib.load(model_filename)
    logging.info("Model loaded successfully!")
else:
    model = RandomForestClassifier()  # Use your existing model or initialize a new one
    logging.error("Model not found. Please train the model first.")

# Start the continuous prediction loop
continuous_prediction(symbol, model)
