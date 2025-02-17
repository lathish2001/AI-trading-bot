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



# Setup logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


prediction_results = []
correct_predictions = 0
incorrect_predictions = 0
prediction_count = 0

# Function to log predictions and results after every 10 predictions with dynamic file name
def log_predictions_to_file():
    global prediction_results, correct_predictions, incorrect_predictions, prediction_count
    
    # Generate a dynamic file name using the current timestamp
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    log_file = f"prediction_results_{timestamp}.csv"
    
    # Convert the results to a DataFrame
    results_df = pd.DataFrame(prediction_results, columns=['Prediction Time', 'Suggestion', 'Actual Outcome', 'Last Price', 'Previous Price', 'Correct', 'Time Interval'])
    
    # Calculate accuracy and save the results
    accuracy = correct_predictions / prediction_count if prediction_count > 0 else 0
    results_df['Accuracy'] = accuracy
    
    # Save to the CSV file with a unique name
    results_df.to_csv(log_file, mode='w', header=True, index=False)
    
    # Reset counters
    prediction_results = []
    correct_predictions = 0
    incorrect_predictions = 0
    prediction_count = 0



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
def retrain_and_update_model_with_check(model, symbol):
    """Retrain model with data checks and retries."""
    data = fetch_real_time_data_with_retries(symbol, period="1d", interval="5m")
    
    if data is None or len(data) < 10:
        logging.error("Insufficient data fetched for retraining. Skipping retraining.")
        return model

    try:
        # Prepare features and target
        X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'ATR', 'SlowK', 'SlowD', 'UpperBand', 'LowerBand']]
        y = (data['Close'].shift(-1) > data['Close']).astype(int)[:-1]
        
        # Clean data
        X = X[:-1].dropna()
        y = y.dropna()

        if X.empty or y.empty:
            logging.error("Features or target variable are empty after preprocessing.")
            return model

        # Retrain model
        model.fit(X, y)
        joblib.dump(model, 'updated_model.pkl')
        logging.info("Model updated and saved as 'updated_model.pkl'.")
    except Exception as e:
        logging.error(f"Error during retraining: {e}")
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

def fetch_real_time_data(symbol, period="5d", interval="15m", retries=3, wait_time=60):
    attempt = 0
    while attempt < retries:
        try:
            logging.info(f"Fetching real-time data for {symbol}. Period: {period}, Interval: {interval}")
            data = yf.download(symbol, period=period, interval=interval)
            if data.empty or len(data) < 20:
                logging.warning(f"Not enough data fetched for {symbol}. Data length: {len(data)}")
                return None
            logging.info(f"Data fetched Successfully {symbol}. Period: {period}, Interval: {interval}")
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data = add_technical_indicators(data)  
            return data
        except Exception as e:
            logging.error(f"Error fetching data for {symbol}: {e}")
            attempt += 1
            if attempt < retries:
                logging.info(f"Retrying... Attempt {attempt + 1}/{retries}")
                time.sleep(wait_time)  # Wait before retrying
            else:
                logging.error(f"Failed to fetch data for {symbol} after {retries} attempts.")
                return None

def fetch_real_time_data_with_retries(symbol, period="1d", interval="5m", retries=3, wait_time=60):
    """Fetch data with retries in case of insufficient data."""
    for attempt in range(retries):
        data = fetch_real_time_data(symbol, period=period, interval=interval)
        if data is not None and len(data) > 10:  # Ensure sufficient data
            return data
        logging.warning(f"Attempt {attempt + 1}/{retries}: Not enough data fetched. Retrying in {wait_time} seconds.")
        time.sleep(wait_time)
    logging.error(f"Failed to fetch enough data for {symbol} after {retries} attempts.")
    return None

def fetch_real_time_data_for_retraining(symbol, period="5d", interval="15m"):
    try:
        logging.info(f"Fetching real-time data for {symbol} for retraining. Period: {period}, Interval: {interval}")
        data = yf.download(symbol, period=period, interval=interval)
        
        # Check if data is sufficient (minimum 20 data points for retraining)
        if data.empty or len(data) < 20:
            logging.warning(f"Not enough data fetched for {symbol}. Data length: {len(data)}")
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        
        # Add technical indicators
        data = add_technical_indicators(data)
        
        # Make sure data is not empty after adding technical indicators
        if data.empty or len(data) < 20:
            logging.warning(f"Data after adding indicators is insufficient for retraining.")
            return None
        
        return data
    except Exception as e:
        logging.error(f"Error fetching data for retraining: {e}")
        attempt += 1
        retries=3
        wait_time=60
        if attempt < retries:
            logging.info(f"Retrying... Attempt {attempt + 1}/{retries}")
            time.sleep(wait_time)  # Wait before retrying
        else:
            logging.error(f"Failed to fetch data for retraining {symbol} after {retries} attempts.")
        

        return None



# Function to make decisions and update model

# Global variables to track the number of predictions and the results
prediction_results = []
correct_predictions = 0
incorrect_predictions = 0
prediction_count = 0

# Function to log predictions and results after every 10 predictions with dynamic file name
def log_predictions_to_file():
    global prediction_results, correct_predictions, incorrect_predictions, prediction_count
    
    # Generate a dynamic file name using the current timestamp
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    log_file = f"prediction_results_{timestamp}.csv"
    
    # Convert the results to a DataFrame
    results_df = pd.DataFrame(prediction_results, columns=['Prediction Time', 'Suggestion', 'Actual Outcome', 'Last Price', 'Previous Price', 'Correct', 'Time Interval'])
    
    # Calculate accuracy and save the results
    accuracy = correct_predictions / prediction_count if prediction_count > 0 else 0
    results_df['Accuracy'] = accuracy
    
    # Save to the CSV file with a unique name
    results_df.to_csv(log_file, mode='w', header=True, index=False)
    
    # Reset counters
    prediction_results = []
    correct_predictions = 0
    incorrect_predictions = 0
    prediction_count = 0

# Function to make decision and update model
def make_decision_and_update(symbol, model):
    global prediction_count, correct_predictions, incorrect_predictions
    
    # Record the time of prediction
    prediction_time = datetime.datetime.now()

    # Make the prediction and assess the risk
    suggestion, risk_level = predict_and_assess_risk(model, symbol)
    if suggestion is None or risk_level is None:
        return model

    logging.info(f"Prediction Time: {prediction_time} - Suggestion: {suggestion} - Risk Level: {risk_level}")

    # Wait for 1 minute (60 seconds) before checking the actual outcome
    time.sleep(60)  # Wait for 1 minute

    # Fetch the latest data to compare the actual outcome
    data = fetch_real_time_data(symbol)
    if data is not None and len(data) > 1:
        last_price = data['Close'].iloc[-1]  # Current price
        previous_price = data['Close'].iloc[-2]  # Previous price

        # Determine the actual market movement (buy if last price > previous, sell if less)
        actual_outcome = 'Buy' if last_price > previous_price else 'Sell'

        # Record the time of actual outcome
        actual_outcome_time = datetime.datetime.now()

        logging.info(f"Prediction Time: {prediction_time} - Actual Outcome Time: {actual_outcome_time}")
        logging.info(f"Prediction: {suggestion} - Actual Outcome: {actual_outcome} - Last Price: {last_price}, Previous Price: {previous_price}")

        # Calculate the time interval between prediction and actual outcome
        time_interval = (actual_outcome_time - prediction_time).total_seconds()

        # Determine if the prediction was correct
        correct = suggestion == actual_outcome
        if correct:
            correct_predictions += 1
        else:
            incorrect_predictions += 1
        
        # Log the prediction result
        prediction_results.append([prediction_time, suggestion, actual_outcome, last_price, previous_price, correct, time_interval])
        prediction_count += 1

        # After every 10 predictions, log the results to the file
        if prediction_count >= 10:
            log_predictions_to_file()

        # Check if the prediction was incorrect
        if not correct:
            logging.error(f"Prediction was wrong. Expected: {actual_outcome}, but predicted: {suggestion}. Retraining model.")
            # Trigger retraining if the prediction was wrong
            model = retrain_model_with_fallback(model, symbol="^NSEI")
        else:
            logging.info(f"Prediction and actual outcome match. No retraining needed.")
    else:
        logging.warning(f"Not enough data available to compare for retraining (Data Length: {len(data)})")
        
    return model


def fetch_past_hour_data(symbol, interval="1m"):
    """Fetch past 1-hour data for retraining."""
    try:
        data = fetch_real_time_data(symbol, period="1h", interval=interval)
        if data is not None and len(data) > 0:
            logging.info(f"Past 1-hour data fetched successfully: {len(data)} rows.")
            return data
        else:
            logging.warning("No data fetched for the past 1 hour.")
    except Exception as e:
        logging.error(f"Error fetching past hour data: {e}")
    return None

def fetch_real_time_data_with_debug(symbol, period="1d", interval="5m", retries=3, wait_time=60):
    """Fetch real-time data with retries and detailed logging."""
    for attempt in range(retries):
        try:
            data = fetch_real_time_data(symbol, period=period, interval=interval)
            if data is not None and len(data) > 0:
                logging.info(f"Data fetched successfully: {len(data)} rows.")
                return data
            logging.warning(f"Attempt {attempt + 1}/{retries}: No data fetched. Retrying in {wait_time} seconds.")
        except Exception as e:
            logging.error(f"Error fetching data: {e}")
        time.sleep(wait_time)
    logging.error(f"Failed to fetch sufficient data for {symbol} after {retries} attempts.")
    return None

def retrain_model_with_debug(model, symbol):
    """Retrain the model with detailed debugging for insufficient data."""
    data = fetch_real_time_data_with_debug(symbol, period="1d", interval="5m")
    if data is None or len(data) < 10:
        logging.error("Insufficient data fetched for retraining. Skipping retraining.")
        return model

    try:
        # Prepare features and target
        X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'ATR', 'SlowK', 'SlowD', 'UpperBand', 'LowerBand']]
        y = (data['Close'].shift(-1) > data['Close']).astype(int)[:-1]

        # Clean data
        X = X[:-1].dropna()
        y = y.dropna()

        if X.empty or y.empty:
            logging.error("Features or target variable are empty after preprocessing.")
            return model

        # Retrain model
        model.fit(X, y)
        joblib.dump(model, 'updated_model.pkl')
        logging.info("Model updated and saved as 'updated_model.pkl'.")
    except Exception as e:
        logging.error(f"Error during retraining: {e}")
    
    return model


def retrain_model_with_fallback(model, symbol):
    """Retrain the model using real-time or past 1-hour data."""
    # Step 1: Attempt to fetch real-time data
    data = fetch_real_time_data_with_debug(symbol, period="1d", interval="5m")
    if data is None or len(data) < 10:
        logging.warning("Real-time data insufficient. Attempting to fetch past 1-hour data.")
        # Step 2: Fall back to past 1-hour data
        data = fetch_past_hour_data(symbol)
        if data is None or len(data) < 10:
            logging.error("Insufficient data for retraining even from past 1 hour. Skipping retraining.")
            return model

    # Step 3: Prepare features and labels
    try:
        X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'ATR', 'SlowK', 'SlowD', 'UpperBand', 'LowerBand']]
        y = (data['Close'].shift(-1) > data['Close']).astype(int)[:-1]

        X = X[:-1].dropna()
        y = y.dropna()

        if X.empty or y.empty:
            logging.error("Features or target variable are empty after preprocessing.")
            return model
# Step 4: Retrain the model
        model.fit(X, y)
        joblib.dump(model, 'updated_model.pkl')
        logging.info("Model updated and saved as 'updated_model.pkl'.")
        continuous_prediction(symbol, model)
    except Exception as e:
        logging.error(f"Error during retraining: {e}")

    return model

# Continuous prediction loop
def continuous_prediction(symbol, model):
    while True:
        model = make_decision_and_update(symbol, model)
        time.sleep(120)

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

