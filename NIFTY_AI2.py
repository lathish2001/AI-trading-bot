import yfinance as yf
import talib
import pandas as pd
import joblib
import datetime
import time
import os
import logging
from sklearn.ensemble import RandomForestClassifier  # Example model, you can replace it with the model you're using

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

# Function to calculate technical indicators and add them to data
def add_technical_indicators(data):
    try:
        # Calculate indicators
        macd, macdsignal, macdhist = calculate_macd(data)
        rsi = calculate_rsi(data)
        
        # Add indicators to the DataFrame
        data['MACD'] = macd
        data['Signal'] = macdsignal
        data['Histogram'] = macdhist
        data['RSI'] = rsi

        # Add additional features (like candlestick patterns and volume indicators)
        data['AvgVolume'] = data['Volume'].rolling(window=14).mean()  # Example of average volume

        # Candlestick patterns (e.g., CDL2CROWS, CDL3BLACKCROWS, etc.)
        data['CDL2CROWS'] = talib.CDL2CROWS(data['Open'], data['High'], data['Low'], data['Close'])
        data['CDL3BLACKCROWS'] = talib.CDL3BLACKCROWS(data['Open'], data['High'], data['Low'], data['Close'])
        data['CDL3INSIDE'] = talib.CDL3INSIDE(data['Open'], data['High'], data['Low'], data['Close'])
        data['CDL3LINESTRIKE'] = talib.CDL3LINESTRIKE(data['Open'], data['High'], data['Low'], data['Close'])

        # Drop rows with NaN values
        data = data.dropna()
        logging.info(f"Processed data with indicators:\n{data.head()}")

    except Exception as e:
        logging.error(f"Error adding technical indicators: {e}")
        return None

    return data

# Function to fetch real-time data and calculate indicators
def fetch_real_time_data(symbol, period="1d"):
    try:
        logging.info(f"Fetching real-time data for {symbol}.")
        data = yf.download(symbol, period=period, interval="1m")

        if data.empty or len(data) < 20:
            logging.warning(f"Not enough data fetched for {symbol}.")
            return None

        # Flatten the multi-level column names (if they exist)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        logging.info(f"Fetched data:\n{data.head()}")

        # Add technical indicators
        data = add_technical_indicators(data)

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

# Function to predict and calculate risk level
def predict_and_assess_risk(model, symbol):
    data = fetch_real_time_data(symbol)
    
    X = prepare_data_for_prediction(symbol, model)
    try:
        prediction = model.predict(X)
        # Risk assessment
        risk_level = assess_risk(data)
        suggestion = 'Buy' if prediction == 1 else 'Sell' if prediction == 0 else 'Do Nothing'
        logging.info(f"Prediction: {suggestion}, Risk: {risk_level} - Time: {datetime.datetime.now()}")
        return suggestion, risk_level
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return None
    else:
        logging.error("No valid data available for prediction.")
        return None

# Function to assess risk based on the current data
def assess_risk(data):
    # Simple example of assessing risk based on volatility (using standard deviation)
    volatility = data['Close'].std()
    if volatility > 2:
        return "High"
    elif volatility > 1:
        return "Medium"
    else:
        return "Low"

# Function to retrain the model with new data
def retrain_and_update_model(model, symbol):
    data = fetch_real_time_data(symbol, period="1d")  # Fetch longer historical data for training

    if data is None:
        logging.error("Failed to fetch data for retraining.")
        return None

    # Prepare features and labels (assuming you have labeled data or you can generate labels based on your strategy)
    X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'CDL2CROWS', 'CDL3BLACKCROWS']]  # Add all necessary features
    y = (data['Close'].shift(-1) > data['Close']).astype(int)  # Example label: 1 if price goes up, else 0

    # Train the model with new data
    model.fit(X, y)
    
    # Save the updated model
    joblib.dump(model, 'updated_model.pkl')
    logging.info("Model updated and saved as 'updated_model.pkl'")

    return model

def make_decision_and_update(symbol, model):
    # Fetch real-time data
    data = fetch_real_time_data(symbol)
    if data is None or data.empty:
        logging.error("No valid data available for prediction.")
        return model

    # Ensure we only use features that the model was trained on
    features = ['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'CDL2CROWS', 'CDL3BLACKCROWS']  # Update as needed
    data_for_prediction = data[features]

    # Check if there is enough data for prediction
    if data_for_prediction.empty:
        logging.error("Insufficient data for prediction.")
        return model

    # Try to predict and assess risk
    try:
        suggestion, risk_level = predict_and_assess_risk(model, symbol)
    except Exception as e:
        logging.error(f"Error during prediction: {e}")
        return model

    if suggestion is None or risk_level is None:
        logging.error("Failed to make prediction or assess risk. Skipping update.")
        return model

    if suggestion == 'Buy':
        logging.info(f"Suggestion: Buy - Risk Level: {risk_level}")
        # Implement logic for when to buy based on your strategy

    elif suggestion == 'Sell':
        logging.info(f"Suggestion: Sell - Risk Level: {risk_level}")
        # Implement logic for sell recommendation based on market analysis

    else:
        logging.info(f"Suggestion: Do Nothing - Risk Level: {risk_level}")

    # If the prediction was wrong (e.g., if the actual market movement doesn't match), retrain the model
    if suggestion == "Buy" and risk_level == "High":  # Example of wrong prediction logic, adjust as needed
        logging.error("Prediction was wrong. Retraining model.")
        model = retrain_and_update_model(model, symbol)

    elif suggestion == "Sell" and risk_level == "Low":  # Example of wrong prediction logic for "Sell"
        logging.error("Prediction was wrong. Retraining model.")
        model = retrain_and_update_model(model, symbol)
    
    return model

# Continuous prediction loop
def continuous_prediction(symbol, model):
    while True:
        model = make_decision_and_update(symbol, model)
        # Sleep for a minute before the next prediction
        time.sleep(60)  # Adjust interval as needed

def test_model_in_real_time(symbol, model):
    logging.info(f"Starting real-time test for {symbol}...")
    try:
        # Fetch real-time data (1-minute interval for testing)
        data = fetch_real_time_data(symbol, period="1d")
        
        if data is None or data.empty:
            logging.error("No valid data available for testing.")
            return

        # Prepare features and predict
        X = prepare_data_for_prediction(symbol, model)
        
        if X is None:
            logging.error("Failed to prepare data for prediction.")
            return

        # Make prediction
        prediction = model.predict(X)
        logging.info(f"Prediction: {'Buy' if prediction == 1 else 'Sell' if prediction == 0 else 'Do Nothing'}")

        # Implement logic to simulate the response to the prediction (this can be backtested manually)
        # For instance, if "Buy", track if the price increases the next minute, and so on.

    except Exception as e:
        logging.error(f"Error during real-time test: {e}")




# Example usage
symbol = "^NSEI"  # NIFTY index symbol on Yahoo Finance
model_filename = 'nifty_prediction_model.pkl'


if os.path.exists(model_filename):
    model = joblib.load(model_filename)
    logging.info("Model loaded successfully!")
else:
    model = RandomForestClassifier()  # Use your existing model or initialize a new one
    logging.error("Model not found. Please train the model first.")

# Example usage
data = fetch_real_time_data(symbol)
test_model_in_real_time("^NSEI", model)

# Start the continuous prediction loop
continuous_prediction(symbol, model)
