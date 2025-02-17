import yfinance as yf
import pandas as pd
import datetime
import numpy as np
import talib as ta
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import xgboost as xgb


# Set up logging
logging.basicConfig(level=logging.INFO)

# Fetch stock data
def fetch_data(symbol, start_date, end_date):
    df = yf.download(symbol, start=start_date, end=end_date)
    df['Target'] = df['Close'].shift(-1)  # Shift the closing price to create the target
    df = df.dropna()  # Drop rows where the target is NaN
    return df

def generate_features(df):
    features = pd.DataFrame(index=df.index)
    
    # Ensure 'Close' is a 1D numpy array
    try:
        close = df['Close'].values  # This ensures it's a numpy array
        logging.info(f"Close prices original shape: {close.shape}")
        
        # Flatten to 1D if it has more than one dimension
        if close.ndim > 1:
            close = close.flatten()  # Flattening any multi-dimensional array
            logging.info(f"Flattened Close prices shape: {close.shape}")
        
        if close.ndim != 1:
            raise ValueError(f"Close prices array is not 1D, actual dimensions: {close.ndim}")
        
        logging.info(f"Close prices array dimensions: {close.ndim}")
    except Exception as e:
        logging.error(f"Error with the 'Close' column: {e}")
        return pd.DataFrame()  # Return empty DataFrame if there's an issue

    try:
        # Add moving averages (make sure the input is 1D)
        features['SMA_50'] = ta.SMA(close, timeperiod=50)
        features['SMA_200'] = ta.SMA(close, timeperiod=200)
    except Exception as e:
        logging.error(f"Error calculating SMA: {e}")
        return pd.DataFrame()  # Return empty DataFrame if there's an issue

    try:
        # Add other technical indicators similarly...
        features['RSI'] = ta.RSI(close, timeperiod=14)
    except Exception as e:
        logging.error(f"Error calculating RSI: {e}")
        features['RSI'] = np.nan  # Fill with NaN if there's an issue

    # Check for NaN values and handle them
    if features.isnull().any().any():
        logging.warning("NaN values found in features. Handling NaN values...")
        
        # Option 1: Drop rows with NaN values
        features = features.dropna()

        # Option 2: Fill NaN values with the column mean
        # features = features.fillna(features.mean())
    
    if features.empty:
        logging.error("Features DataFrame is empty. Check the input data.")
    
    return features



# Generate target variable (up/down movement)
def generate_target(df):
    df['Return'] = df['Close'].pct_change()  # Calculate percentage change
    df['Target'] = np.where(df['Return'] > 0, 1, 0)  # 1 if the stock price went up, else 0
    target = df['Target'].shift(-1).dropna()  # Use the next day's movement as the target
    return target


def train_random_forest(X_train, X_test, y_train, y_test):
    # Initialize the Random Forest model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Train the model
    rf_model.fit(X_train, y_train)
    
    # Predict on the test set
    y_pred = rf_model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy

def train_xgboost(X_train, X_test, y_train, y_test):
    # Initialize the XGBoost model
    xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42)
    
    # Train the model
    xgb_model.fit(X_train, y_train)
    
    # Predict on the test set
    y_pred = xgb_model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy


# Train and evaluate models

def train_and_evaluate(symbol):
    # Fetch data
    start_date = (datetime.datetime.now() - datetime.timedelta(days=4*365)).strftime('%Y-%m-%d')
    end_date = datetime.datetime.now().strftime('%Y-%m-%d')
    df = fetch_data(symbol, start_date, end_date)
    
    # Check if data is fetched
    if df.empty:
        logging.error(f"No data fetched for {symbol}. Please check the symbol or the date range.")
        return None, None

    # Generate features
    features = generate_features(df)
    if features.empty:
        logging.error("No valid features were generated. Exiting model training.")
        return None, None
    
    # Generate target
    target = generate_target(df)
    if target.empty:
        logging.error("Target data is empty. Exiting model training.")
        return None, None

    # Ensure that features and target are aligned
    if len(features) != len(target):
        logging.warning(f"Features length: {len(features)}, Target length: {len(target)}")
        # Align by trimming the target to match the feature set
        target = target[:len(features)]

    # Log target values
    logging.info(f"Target values (first 10 rows): {target.head(10)}")
    logging.info(f"Target type: {target.dtype}, Target unique values: {target.unique()}")
    
    # Ensure target is binary
    if not np.all(np.isin(target, [0, 1])):
        logging.error("Target is not binary. Please check the target generation.")
        return None, None

    # Ensure target is of integer type (as required by classifiers)
    target = target.astype(int)

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, shuffle=False)
    
    if X_train.empty or X_test.empty:
        logging.error("Training or testing data is empty. Cannot proceed.")
        return None, None

    # Model training and evaluation...
    rf_acc = train_random_forest(X_train, X_test, y_train, y_test)
    xgb_acc = train_xgboost(X_train, X_test, y_train, y_test)
    
    return rf_acc, xgb_acc


# Run the evaluation for NIFTY symbol
if __name__ == "__main__":
    symbol = "^NSEI"  # NIFTY index symbol
    rf_acc, xgb_acc = train_and_evaluate(symbol)
    
    # Check if results are valid before logging
    if rf_acc is not None and xgb_acc is not None:
        logging.info(f"Random Forest Test Accuracy: {rf_acc:.4f}")
        logging.info(f"XGBoost Test Accuracy: {xgb_acc:.4f}")
    else:
        logging.error("Model training failed. Cannot log accuracy.")