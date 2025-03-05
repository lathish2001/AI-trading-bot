import time
import datetime
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import ta
import tensorflow as tf
import xgboost as xgb
from tensorflow.keras.losses import MeanSquaredError
from newsapi import NewsApiClient
import openpyxl
from datetime import datetime as dt, timedelta
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize NewsAPI client (replace with your key)
NEWSAPI_KEY = "c8bdf9a6c464442398881c97355d5a9e"
try:
    newsapi = NewsApiClient(api_key=NEWSAPI_KEY)
except Exception as e:
    logger.error(f"❌ NewsAPI initialization failed: {e}. Proceeding without news sentiment.")
    newsapi = None

# Global cache for recent data
historical_buffer = None

# Use the provided function to fetch real-time data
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

def add_technical_indicators(df):
    df = df.copy()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    
    # MACD
    macd_indicator = ta.trend.MACD(df['Close'])
    df['MACD'] = macd_indicator.macd()
    
    # RSI
    df['RSI'] = ta.momentum.RSIIndicator(df['Close']).rsi()
    
    # Stochastic Oscillator
    stoch_indicator = ta.momentum.StochasticOscillator(
        high=df['High'], low=df['Low'], close=df['Close']
    )
    df['Stoch'] = stoch_indicator.stoch()
    
    # Momentum (ROC)
    df['Momentum'] = ta.momentum.ROCIndicator(df['Close']).roc()
    
    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close=df['Close'])
    df['Upper_Band'] = bb.bollinger_hband()
    df['Lower_Band'] = bb.bollinger_lband()
    
    # Additional rolling features
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['Volatility_20'] = df['Close'].rolling(window=20).std()
    
    # Create lag features for 'Close'
    for lag in range(1, 6):
        df[f'Close_Lag_{lag}'] = df['Close'].shift(lag)
    
    df.dropna(inplace=True)
    return df

def normalize_data(df, scaler=None):
    numeric_df = df.select_dtypes(include=[np.number])
    scaler = MinMaxScaler()
    scaled_numeric = scaler.fit_transform(numeric_df)
    scaled_df = pd.DataFrame(scaled_numeric, columns=numeric_df.columns, index=df.index)
    return scaled_df, scaler

def create_sequences(data, sequence_length):
    sequences, labels = [], []
    for i in range(len(data) - sequence_length):
        sequences.append(data[i:i + sequence_length])
        labels.append(data[i + sequence_length, 0])
    return np.array(sequences), np.array(labels)

def build_xgb_features(df, max_lag=10):
    data = df.copy()
    for lag in range(1, max_lag + 1):
        data[f'Close_Lag_{lag}'] = data['Close'].shift(lag)
    data.dropna(inplace=True)
    return data

def rescale_predictions(y_pred, y_true, df, scaler):
    n_features = df.shape[1]
    y_pred_full = np.hstack((y_pred.reshape(-1, 1), np.zeros((y_pred.shape[0], n_features - 1))))
    y_true_full = np.hstack((y_true.reshape(-1, 1), np.zeros((y_true.shape[0], n_features - 1))))
    y_pred_rescaled = scaler.inverse_transform(y_pred_full)[:, 0]
    y_true_rescaled = scaler.inverse_transform(y_true_full)[:, 0]
    return y_pred_rescaled, y_true_rescaled

def get_news_sentiment():
    if newsapi is None:
        return 0.0
    try:
        news = newsapi.get_everything(q='NIFTY 50 OR NSE', 
                                     language='en', 
                                     sort_by='relevancy', 
                                     page_size=5)
        articles = news['articles']
        if not articles:
            return 0.0
        sentiment_score = 0
        for article in articles:
            title = article['title'].lower()
            if 'rise' in title or 'up' in title or 'bullish' in title:
                sentiment_score += 1
            elif 'fall' in title or 'down' in title or 'bearish' in title:
                sentiment_score -= 1
        return min(max(sentiment_score / len(articles), -1.0), 1.0)
    except Exception as e:
        logger.error(f"❌ News API error: {e}")
        return 0.0

def prepare_realtime_features(df, sequence_length, scaler, historical_data=None):
    if historical_data is not None:
        combined_df = pd.concat([historical_data.tail(sequence_length - 1), df])
    else:
        combined_df = df
    combined_df = add_technical_indicators(combined_df)
    
    # Add news sentiment as a feature (scaled between 0 and 1)
    sentiment = get_news_sentiment()
    combined_df['News_Sentiment'] = (sentiment + 1) / 2
    
    normalized_df, _ = normalize_data(combined_df, scaler)
    latest_sequence = normalized_df.values[-sequence_length:]
    if latest_sequence.shape[0] < sequence_length:
        if historical_data is not None:
            padding = historical_data.tail(sequence_length).values
        else:
            padding = np.repeat(normalized_df.values[-1:], sequence_length - len(latest_sequence), axis=0)
        latest_sequence = np.vstack([padding, latest_sequence])
    X_realtime_lstm = latest_sequence.reshape(1, sequence_length, -1)
    
    xgb_features = build_xgb_features(normalized_df.tail(1), max_lag=10).drop('Close', axis=1).values
    return X_realtime_lstm, xgb_features, sentiment

# Load trained LSTM model
try:
    model_lstm = tf.keras.models.load_model("lstm_model_version_2.h5", custom_objects={"mse": MeanSquaredError()})
    logger.info("✅ LSTM model loaded successfully.")
except Exception as e:
    logger.error(f"❌ Failed to load LSTM model: {e}")
    raise Exception("Please ensure lstm_model_version_2.h5 is available.")

# Initialize scaler
scaler = MinMaxScaler()

# Initialize XGBoost (replace with actual best_params from training)
best_params = {
    'objective': 'reg:squarederror',
    'n_estimators': 300,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_lambda': 1.0,
    'min_child_weight': 3,
    'gamma': 0.1
}
best_model_xgb = xgb.XGBRegressor(**best_params, random_state=42)

# Prediction loop with Excel saving
prediction_count = 0
predictions_df = pd.DataFrame(columns=['Timestamp', 'LSTM_Prediction', 'XGBoost_Prediction', 'News_Sentiment'])

logger.info("Starting real-time prediction loop...")
while True:
    realtime_df = fetch_real_time_data("^NSEI", period="1d")  # Use the provided function for NIFTY 50
    if realtime_df is None and historical_buffer is not None:
        # Use cached data if real-time fetch fails
        realtime_df = historical_buffer.tail(1)
    
    if realtime_df is not None:
        # Update historical buffer (limit to 1 day, ~390 minutes)
        if historical_buffer is None:
            historical_buffer = realtime_df
        else:
            historical_buffer = pd.concat([historical_buffer, realtime_df]).tail(390)
        
        # Prepare features
        X_realtime_lstm, X_realtime_xgb, sentiment = prepare_realtime_features(realtime_df, sequence_length=30, scaler=scaler, historical_data=historical_buffer)
        
        # Fit scaler if not yet fitted
        if not hasattr(scaler, 'scale_'):
            _, scaler = normalize_data(historical_buffer, scaler)
        
        # Predict
        pred_lstm = model_lstm.predict(X_realtime_lstm)
        pred_xgb = best_model_xgb.predict(X_realtime_xgb)
        
        # Rescale predictions
        pred_lstm_rescaled, _ = rescale_predictions(pred_lstm, np.zeros(1), historical_buffer, scaler)
        pred_xgb_rescaled, _ = rescale_predictions(pred_xgb.reshape(1, -1), np.zeros(1), historical_buffer, scaler)
        
        # Train XGBoost incrementally (optional)
        if prediction_count % 10 == 0:
            xgb_features = build_xgb_features(historical_buffer).drop('Close', axis=1).values
            best_model_xgb.fit(xgb_features, historical_buffer['Close'].values)
        
        # Record prediction
        current_time = dt.now().strftime("%Y-%m-%d %H:%M:%S")
        new_prediction = pd.DataFrame({
            'Timestamp': [current_time],
            'LSTM_Prediction': [pred_lstm_rescaled[0]],
            'XGBoost_Prediction': [pred_xgb_rescaled[0]],
            'News_Sentiment': [sentiment]
        })
        predictions_df = pd.concat([predictions_df, new_prediction], ignore_index=True)
        prediction_count += 1
        
        # Output predictions
        logger.info(f"[{current_time}] LSTM Prediction: {pred_lstm_rescaled[0]:.2f}, "
                    f"XGBoost Prediction: {pred_xgb_rescaled[0]:.2f}, "
                    f"News Sentiment: {sentiment:.2f}")
        
        # Save to Excel every 10 predictions
        if prediction_count % 10 == 0:
            predictions_df.to_excel("nifty50_predictions.xlsx", index=False)
            logger.info(f"✅ Saved {prediction_count} predictions to nifty50_predictions.xlsx")
            predictions_df = pd.DataFrame(columns=['Timestamp', 'LSTM_Prediction', 'XGBoost_Prediction', 'News_Sentiment'])  # Reset
    
    # Wait for 5 minutes to avoid rate limiting
    time.sleep(300)  # 5 minutes