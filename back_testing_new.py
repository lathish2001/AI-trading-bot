import logging

from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import fetch_historical_data

fetch_historical_data = fetch_historical_data()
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