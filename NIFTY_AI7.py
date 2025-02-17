import yfinance as yf
import talib
import talib as ta
import pandas as pd
import joblib
import datetime
import time
import os
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, TimeSeriesSplit
import optuna
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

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

import yfinance as yf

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
        data = add_technical_indicators(data)  # Add indicators to the data
        return data
    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return None

# Function to perform backtest cross-validation
def perform_backtest_cross_validation(symbol, model, cv_splits=5):
    try:
        logging.info(f"Performing backtest cross-validation for {symbol}.")
        data = fetch_historical_data(symbol, period="1y", interval="1d")  # 1 year of data
        if data is None or data.empty:
            logging.error("Insufficient data for backtesting.")
            return None

        # Prepare features and target
        X = data[['MACD', 'Signal', 'Histogram', 'RSI', 'AvgVolume', 'ATR', 'SlowK', 'SlowD', 'UpperBand', 'LowerBand']]
        y = (data['Close'].shift(-1) > data['Close']).astype(int)[:-1]  # Binary target: Next-day price movement
        X = X[:-1].dropna()
        y = y.dropna()

        if X.empty or y.empty:
            logging.error("Features or target variable are empty after preprocessing.")
            return None

        # TimeSeriesSplit for backtesting
        tscv = TimeSeriesSplit(n_splits=cv_splits)
        scores = cross_val_score(model, X, y, cv=tscv, scoring='accuracy')
        mean_score = scores.mean()
        logging.info(f"Backtest Cross-Validation Scores: {scores}")
        logging.info(f"Mean Accuracy: {mean_score:.4f}")
        return mean_score
    except Exception as e:
        logging.error(f"Error during backtest cross-validation: {e}")
        return None

# Function to evaluate profitability (simplified approach)
def evaluate_profitability(symbol, model):
    """
    Evaluate the profitability of the model's predictions on historical data.
    
    Args:
        symbol (str): The stock symbol.
        model (sklearn model): The trained model.
    
    Returns:
        profit (float): The total profit based on the model's predictions.
    """
    try:
        # Fetch data and prepare features
        data = fetch_data(symbol)  # Fetch historical data
        X, y = prepare_features(data)  # Prepare features and target
        
        # Debug: Check the columns in 'data' to ensure 'Close' exists
        print("Columns in data:", data.columns)

        # Ensure there are no missing values in the features or target
        if ('Close', symbol) not in data.columns:
            raise ValueError(f"The 'Close' column for symbol {symbol} is missing in the data.")

        # Drop rows where 'Close' is NaN
        data_clean = data.dropna(subset=[('Close', symbol)])  # Drop rows where 'Close' is NaN
        
        # Debug: Check the shape of the cleaned data
        print(f"Shape of cleaned data: {data_clean.shape}")

        # Reset index for both X and data_clean to simplify index handling
        data_clean_reset = data_clean.reset_index(drop=True)
        X_reset = X.reset_index(drop=True)  # Reset index for X as well
        
        # Debug: Check the first few rows after resetting index
        print(f"First few rows of X_reset: {X_reset.head()}")
        print(f"First few rows of data_clean_reset: {data_clean_reset.head()}")

        # Check and align indices using reindex to handle any mismatches
        X_reset_aligned = X_reset.reindex(data_clean_reset.index).dropna()  # Reindex to align with cleaned data
        
        # Debug: Check the alignment of X_reset with data_clean
        print(f"First few rows of aligned X_reset: {X_reset_aligned.head()}")

        # Check for any potential NaNs in the features
        X_reset_aligned = X_reset_aligned.dropna()

        # Debug: Check for NaN values after dropping
        print(f"Shape of X_reset after dropping NaNs: {X_reset_aligned.shape}")

        # Predict using the trained model only for the rows that are aligned
        predictions = model.predict(X_reset_aligned)

        # Debug: Check the first few predictions
        print(f"First few predictions: {predictions[:5]}")

        # Ensure the predictions are a pandas Series with the same index as data_clean
        predictions_series = pd.Series(predictions, index=X_reset_aligned.index)

        # Calculate returns (percentage change in closing price)
        pct_change = data_clean_reset[('Close', symbol)].pct_change()

        # Debug: Check first few percentage changes
        print(f"First few percentage changes: {pct_change.head()}")

        # Only calculate strategy returns for the valid predictions
        strategy_returns = predictions_series.shift(1) * pct_change[predictions_series.index]

        # Debug: Check first few strategy returns
        print(f"First few strategy returns: {strategy_returns.head()}")

        # Calculate total profitability (sum of strategy returns)
        profit = strategy_returns.sum()

        # Debug: Print total profit
        print(f"Total profit: {profit}")

        return profit

    except Exception as e:
        print(f"Error in evaluating profitability for symbol {symbol}: {e}")
        return None


# Function to plot feature importance
def plot_feature_importance(model, feature_names):
    importance = model.feature_importances_
    feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importance})
    feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'])
    plt.xlabel('Importance')
    plt.title('Feature Importance')
    plt.show()

# Function to optimize model with GridSearchCV
def optimize_model_with_grid_search(symbol, model):
    data = fetch_historical_data(symbol, period="1mo")  # Fetch data for training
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

        # Define parameter grid for GridSearchCV
        param_grid = {
            'n_estimators': [50, 100, 150, 200],
            'max_depth': [3, 5, 10, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }

        grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X, y)

        best_model = grid_search.best_estimator_
        logging.info(f"Best parameters: {grid_search.best_params_}")
        logging.info(f"Best cross-validated score: {grid_search.best_score_:.4f}")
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
        data = fetch_historical_data(symbol, period="1y")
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
    return best_model

symbol = '^NSEI'  # Nifty 50 symbol

# Step 1: Fetch data
data = fetch_data(symbol)

# Step 2: Prepare features and target
X, y = prepare_features(data)

# Step 3: Initialize and train the model (e.g., RandomForestClassifier)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# Step 4: Evaluate profitability
profit = evaluate_profitability(symbol, model)  # You can define profitability logic here
print(f'Profitability: {profit}')
