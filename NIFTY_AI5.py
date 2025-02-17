import yfinance as yf
import talib
import pandas as pd
import joblib
import datetime
import time
import os
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score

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
        data['ATR'] = talib.ATR(data['High'], data['Low'], data['Close'], timeperiod=14)
        data['SlowK'], data['SlowD'] = talib.STOCH(data['High'], data['Low'], data['Close'])
        data['UpperBand'], data['MiddleBand'], data['LowerBand'] = talib.BBANDS(data['Close'], timeperiod=20)
        data = data.dropna()  # Remove rows with NaN values
        return data
    except Exception as e:
        logging.error(f"Error adding technical indicators: {e}")
        return None

# Function to fetch real-time data for prediction
def fetch_real_time_data(symbol, period="1wk", interval="1d"):  # Change the period to 1 week and interval to 1 day
    try:
        logging.info(f"Fetching real-time data for {symbol}.")
        data = yf.download(symbol, period=period, interval=interval)  # Adjusting interval and period
        if data.empty or len(data) < 20:
            logging.warning(f"Not enough data fetched for {symbol}. Attempting shorter time period.")
            # Retry with a different period if not enough data
            data = yf.download(symbol, period="5d", interval="1d")
            if data.empty or len(data) < 20:
                logging.error(f"Still not enough data fetched for {symbol}.")
                return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = add_technical_indicators(data)
        return data
    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return None




# Function to train the model (validation done here)
def train_and_validate_model(symbol):
    data = fetch_real_time_data(symbol, period="1mo")  # Fetch data for training
    if data is None:
        logging.error("Data fetch failed. Cannot train model.")
        return None

    try:
        # Features and target
        X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'ATR', 'SlowK', 'SlowD', 'UpperBand', 'LowerBand']]
        y = (data['Close'].shift(-1) > data['Close']).astype(int)[:-1]  # Target: Next-day price movement
        
        # Ensure X and y are aligned and have no NaN values
        X = X[:-1].dropna()
        y = y.dropna()

        if X.empty or y.empty:
            logging.error("Features or target variable are empty after preprocessing.")
            return None

        # Model training with cross-validation for validation
        model = RandomForestClassifier(random_state=42)
        scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        logging.info(f"Cross-Validation Accuracy Scores: {scores}")
        logging.info(f"Mean Accuracy: {scores.mean():.4f}")

        # Train the model on the full dataset
        model.fit(X, y)
        joblib.dump(model, 'trained_model.pkl')
        logging.info("Model trained and saved as 'trained_model.pkl'.")
        
        return model
    except Exception as e:
        logging.error(f"Error during model training: {e}")
        return None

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

def assess_risk(data):
    volatility = data['Close'].std()
    if volatility > 2:
        return "High"
    elif volatility > 1:
        return "Medium"
    else:
        return "Low"

# Ensure predict_and_assess_risk is defined above or properly imported
def predict_and_assess_risk(model, symbol):
    data = fetch_real_time_data(symbol)
    print(model)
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


# Function to make decisions and update model based on prediction accuracy
def make_decision_and_update(symbol, model):
    suggestion, risk_level = predict_and_assess_risk(model, symbol)
    if suggestion is None or risk_level is None:
        return model
    logging.info(f"Suggestion: {suggestion} - Risk Level: {risk_level}")

    # Example logic for incorrect predictions (accuracy check)
    data = fetch_real_time_data(symbol)
    if data is not None and len(data) > 1:
        # Actual outcome (for simplicity, comparing current vs next day)
        actual_outcome = 'Buy' if data['Close'].iloc[-1] < data['Close'].iloc[-2] else 'Sell'
        if suggestion != actual_outcome:  # Wrong prediction
            logging.error(f"Prediction was wrong. Retraining model.")
            model = retrain_and_update_model(model, symbol)
    return model

# Function to retrain the model
def retrain_and_update_model(model, symbol):
    data = fetch_real_time_data(symbol, period="1d")
    if data is None:
        logging.error("Failed to fetch data for retraining.")
        return model
    X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'ATR', 'SlowK', 'SlowD', 'UpperBand', 'LowerBand']]
    y = (data['Close'].shift(-1) > data['Close']).astype(int)
    model.fit(X, y)
    joblib.dump(model, 'updated_model.pkl')
    logging.info("Model updated and saved as 'updated_model.pkl'")
    return model

# Function to continuously check predictions and update model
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
    model = train_and_validate_model(symbol)  # Train and validate model if not found

# Start the continuous prediction loop
continuous_prediction(symbol, model)
