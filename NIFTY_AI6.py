import yfinance as yf 
import talib
import pandas as pd
import joblib
import datetime
import time
import os
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score
import optuna
import Back_testing_NIFTY
import realtime_testing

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


# Function to prepare data for prediction
def prepare_data_for_prediction(symbol, model):
    data = fetch_real_time_data(symbol)
    if data is None:
        logging.error(f"Failed to fetch real-time data for {symbol}.")
        return None
    required_features = model.feature_names_in_ # Retrieve expected feature names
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
    X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'ATR', 'SlowK', 'SlowD', 'UpperBand', 'LowerBand']]
    y = (data['Close'].shift(-1) > data['Close']).astype(int)
    model.fit(X, y)
    joblib.dump(model, 'updated_model.pkl')
    logging.info("Model updated and saved as 'updated_model.pkl'")
    return model

# Function to optimize model with GridSearchCV
from sklearn.model_selection import GridSearchCV, cross_val_score

def optimize_model_with_grid_search(symbol):
    data = fetch_real_time_data(symbol, period="1mo")  # Fetch data for training
    if data is None:
        logging.error("Data fetch failed. Cannot perform grid search.")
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

        # Define parameter grid for RandomForestClassifier
        param_grid = {
            'n_estimators': [50, 100, 150],
            'max_depth': [3, 5, 10, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }

        model = RandomForestClassifier(random_state=42)

        # Use cross_val_score to evaluate initial performance
        scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        logging.info(f"Initial Cross-Validation Scores: {scores}")
        logging.info(f"Mean Accuracy: {scores.mean():.4f}")

        # Grid Search with Cross-Validation
        grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X, y)

        best_model = grid_search.best_estimator_
        logging.info(f"Best parameters: {grid_search.best_params_}")
        logging.info(f"Best cross-validated score: {grid_search.best_score_:.4f}")

        # Save the optimized model
        joblib.dump(best_model, 'optimized_model.pkl')
        logging.info("Optimized model saved as 'optimized_model.pkl'.")

        return best_model
    except Exception as e:
        logging.error(f"Error during model optimization: {e}")
        return None
 

# Function to optimize model with Optuna
def optimize_model_with_optuna(symbol):
    def objective(trial):
        n_estimators = trial.suggest_int('n_estimators', 100, 500)
        max_depth = trial.suggest_int('max_depth', 5, 30)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 4)
        max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features
        )
        data = fetch_real_time_data(symbol, period="1y")
        X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'ATR', 'SlowK', 'SlowD', 'UpperBand', 'LowerBand']]
        y = (data['Close'].shift(-1) > data['Close']).astype(int)

        score = cross_val_score(model, X.dropna(), y.dropna(), cv=5, scoring='accuracy')
        return score.mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50)
    logging.info(f"Best Parameters: {study.best_params}")

    best_model = RandomForestClassifier(
        n_estimators=study.best_params['n_estimators'],
        max_depth=study.best_params['max_depth'],
        min_samples_split=study.best_params['min_samples_split'],
        min_samples_leaf=study.best_params['min_samples_leaf'],
        max_features=study.best_params['max_features']
    )
    best_model.fit(X.dropna(), y.dropna())
    joblib.dump(best_model, 'optimized_model.pkl')
    return best_model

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

# Function to make decisions and update model
def make_decision_and_update(symbol, model):
    suggestion, risk_level = predict_and_assess_risk(model, symbol)
    if suggestion is None or risk_level is None:
        return model  # Exit if prediction or risk level is unavailable
    logging.info(f"Suggestion: {suggestion} - Risk Level: {risk_level}")

    # Fetch the latest data to compare the actual outcome
    data = fetch_real_time_data(symbol)
    if data is None or len(data) <= 1:
        logging.warning(f"Not enough data to compare prediction for {symbol}.")
        return model
    time.sleep(60)
    # Logic to check if the prediction was correct
    actual_outcome = 'Buy' if data['Close'].iloc[-1] > data['Close'].iloc[-2] else 'Sell'

    if suggestion != actual_outcome:  # Wrong prediction
        logging.error(f"Prediction was wrong. Expected {actual_outcome}, but got {suggestion}. Retraining model.")
        model = retrain_and_update_model(model, symbol)  # Retrain the model
    else:
        logging.info("Prediction was correct. No retraining necessary.")
    
    return model

def fetch_historical_data(symbol, period="60y", interval="1d"):
    """
    Fetch historical data for a given symbol.
    Change interval to '1d' to fetch daily data instead of minute data.
    """
    try:
        logging.info(f"Fetching historical data for {symbol} with {period} and interval {interval}.")
        data = yf.download(symbol, period=period, interval=interval)  # Use 1d interval
        if data.empty or len(data) < 20:
            logging.warning(f"Not enough data fetched for {symbol}.")
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = add_technical_indicators(data)  # Add indicators to the data
        return data
    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return None

# Continuous prediction loop
def continuous_prediction(symbol, model):
    while True:
        model = make_decision_and_update(symbol, model)
        time.sleep(60)

def perform_backtest_cross_validation(symbol, model, cv_splits=5):
    """
    Perform backtesting cross-validation on the model using historical data.

    Args:
        symbol (str): Stock symbol to fetch historical data for backtesting.
        model: Pre-trained model to be validated.
        cv_splits (int): Number of cross-validation splits for backtesting.

    Returns:
        float: Mean accuracy score across all backtesting splits.
    """
    try:
        logging.info(f"Performing backtest cross-validation for {symbol}.")
        
        # Fetch historical data for backtesting
        data = fetch_historical_data(symbol, period="1y", interval="1d")  # 1 year of data
        if data is None or data.empty:
            logging.error("Insufficient data for backtesting.")
            return None

        # Prepare features and target
        X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'ATR', 'SlowK', 'SlowD', 'UpperBand', 'LowerBand']]
        y = (data['Close'].shift(-1) > data['Close']).astype(int)[:-1]  # Binary target: Next-day price movement
        
        # Ensure no NaN values
        X = X[:-1].dropna()
        y = y.dropna()

        if X.empty or y.empty:
            logging.error("Features or target variable are empty after preprocessing.")
            return None

        # Backtesting cross-validation
        scores = cross_val_score(model, X, y, cv=cv_splits, scoring='accuracy')
        mean_score = scores.mean()
        logging.info(f"Backtest Cross-Validation Scores: {scores}")
        logging.info(f"Mean Accuracy: {mean_score:.4f}")

        return mean_score
    except Exception as e:
        logging.error(f"Error during backtest cross-validation: {e}")
        return None

# Example usage
symbol = "^NSEI"  # NIFTY index symbol on Yahoo Finance
model_filename = 'updated_model.pkl'

if os.path.exists(model_filename):
    model = joblib.load(model_filename)
    logging.info("Model loaded successfully!")
else:
    model = RandomForestClassifier()  # Use your existing model or initialize a new one
    logging.error("Model not found. Please train the model first.")


backtest_score = perform_backtest_cross_validation(symbol, model)
if backtest_score is not None:
    logging.info(f"Backtest Cross-Validation Accuracy: {backtest_score:.4f}")
else:
    logging.warning("Backtesting could not be performed.")
# Start the continuous prediction loop
continuous_prediction(symbol, model)

# real time testing
realtime_testing =  realtime_testing()
# Initialize model (assuming model is already trained and loaded)
if os.path.exists(model_filename):
    model = joblib.load(model_filename)
    logging.info("Model loaded successfully!")
else:
    model = RandomForestClassifier()  # Use your existing model or initialize a new one
    logging.error("Model not found. Please train the model first.")

# Initialize RealTimeTester for NIFTY index
tester = realtime_testing.RealTimeTester(model, '^NSEI')

# Run real-time testing for 10 predictions with a 1-minute interval
efficiency = tester.run_real_time_testing(num_predictions=10, sleep_interval=60)

# Log efficiency result
logging.info(f"Final Model Efficiency: {efficiency:.2f}%")
