import time
import datetime
import numpy as np
import pandas as pd
import talib
import yfinance as yf
import logging
import openpyxl
import ta
import tensorflow as tf
import xgboost as xgb
from tensorflow.keras.losses import MeanSquaredError
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime as dt, timedelta
from sklearn.preprocessing import MinMaxScaler

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize scalers and APIs
scaler = MinMaxScaler()
NEWSAPI_KEY = "c8bdf9a6c464442398881c97355d5a9e"
try:
    newsapi = NewsApiClient(api_key=NEWSAPI_KEY)
except Exception as e:
    logger.error(f"❌ NewsAPI initialization failed: {e}. Proceeding without news sentiment.")
    newsapi = None
analyzer = SentimentIntensityAnalyzer()

# Global variables
historical_buffer = None
capital = 100000
capital_history = []
trades = []

# Fetch market data
def fetch_real_time_data(symbol, period="1d"):
    try:
        logging.info(f"Fetching real-time data for {symbol}.")
        data = yf.download(symbol, period=period, interval="1m")
        if data.empty or len(data) < 30:
            logging.warning(f"Not enough data fetched for {symbol}.")
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = add_technical_indicators(data)
        return data
    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return None

# Add technical indicators
def add_technical_indicators(df):
    df = df.copy()
    if len(df) < 50:
        return df
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    macd_indicator = ta.trend.MACD(df['Close'])
    df['MACD'] = macd_indicator.macd()
    df['RSI'] = ta.momentum.RSIIndicator(df['Close']).rsi()
    stoch_indicator = ta.momentum.StochasticOscillator(high=df['High'], low=df['Low'], close=df['Close'])
    df['Stoch'] = stoch_indicator.stoch()
    df['Momentum'] = ta.momentum.ROCIndicator(df['Close']).roc()
    bb = ta.volatility.BollingerBands(close=df['Close'])
    df['Upper_Band'] = bb.bollinger_hband()
    df['Lower_Band'] = bb.bollinger_lband()
    return df.dropna()

# Fetch news sentiment
def get_news_sentiment():
    if newsapi is None:
        return 0.0
    try:
        news = newsapi.get_everything(q='NIFTY 50 OR NSE', language='en', sort_by='relevancy', page_size=5)
        articles = news['articles']
        return np.mean([analyzer.polarity_scores(article['title'])['compound'] for article in articles]) if articles else 0.0
    except Exception as e:
        logger.error(f"❌ News API error: {e}")
        return 0.0

# Normalize data
def normalize_data(df, scaler):
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return df, scaler
    scaled_df = pd.DataFrame(scaler.fit_transform(numeric_df), columns=numeric_df.columns, index=df.index)
    return scaled_df, scaler

# Prepare real-time features
def prepare_realtime_features(df, sequence_length, scaler, historical_data=None):
    combined_df = pd.concat([historical_data.tail(sequence_length - 1), df]) if historical_data is not None else df
    combined_df = add_technical_indicators(combined_df)
    sentiment = get_news_sentiment()
    combined_df['News_Sentiment'] = (sentiment + 1) / 2
    normalized_df, _ = normalize_data(combined_df, scaler)
    latest_sequence = normalized_df.values[-sequence_length:] if normalized_df.shape[0] >= sequence_length else None
    return latest_sequence.reshape(1, sequence_length, -1) if latest_sequence is not None else None, sentiment

# Rescale predictions
def rescale_predictions(y_pred, df, scaler):
    n_features_scaler = scaler.n_features_in_
    n_features_df = df.shape[1]
    if n_features_scaler != n_features_df:
        return None
    y_pred_full = np.hstack((y_pred.reshape(-1, 1), np.zeros((y_pred.shape[0], n_features_scaler - 1))))
    try:
        y_pred_rescaled = scaler.inverse_transform(y_pred_full)[:, 0]
        return y_pred_rescaled
    except:
        return None

# Generate buy/sell signals
def generate_signal(pred_price, last_close, rsi, macd, sentiment):
    if pred_price > last_close and rsi < 30 and macd > 0 and sentiment > 0:
        return 1  # BUY
    elif pred_price < last_close and rsi > 70 and macd < 0 and sentiment < 0:
        return -1  # SELL
    return 0  # HOLD



# Real-time Prediction Loop
logger.info("Starting real-time prediction loop...")
predictions_df = pd.DataFrame(columns=['Timestamp', 'LSTM_Prediction', 'News_Sentiment', 'Signal', 'Capital'])
realtime_df = fetch_real_time_data("^NSEI", period="1d")
if realtime_df is None:
    exit()

historical_buffer = pd.concat([historical_buffer, realtime_df]).tail(400) if historical_buffer is not None else realtime_df
X_realtime_lstm, sentiment = prepare_realtime_features(realtime_df, sequence_length=30, scaler=scaler, historical_data=historical_buffer)
if X_realtime_lstm is None:
    time.sleep(60)

model_lstm = tf.keras.models.load_model("lstm_model_version_3.h5", custom_objects={"mse": MeanSquaredError()})
pred_lstm = model_lstm.predict(X_realtime_lstm).flatten()
pred_lstm_rescaled = rescale_predictions(pred_lstm, historical_buffer, scaler)

if pred_lstm_rescaled is not None:
    last_close_price = realtime_df['Close'].iloc[-1]
    macd = realtime_df['MACD'].iloc[-1]
    rsi = realtime_df['RSI'].iloc[-1]
    signal = generate_signal(pred_lstm_rescaled[0], last_close_price, rsi, macd, sentiment)
    current_time = dt.now().strftime("%Y-%m-%d %H:%M:%S")
    new_prediction = pd.DataFrame({'Timestamp': [current_time], 'LSTM_Prediction': [pred_lstm_rescaled[0]], 'News_Sentiment': [sentiment], 'Signal': [signal], 'Capital': [capital]})
    predictions_df = pd.concat([predictions_df, new_prediction], ignore_index=True)
