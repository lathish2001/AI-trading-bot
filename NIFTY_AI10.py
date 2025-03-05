import time
import datetime
import numpy as np
import pandas as pd
import talib
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import ta
import tensorflow as tf
import xgboost as xgb
from tensorflow.keras.losses import MeanSquaredError
import matplotlib.pyplot as plt
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import openpyxl
from datetime import datetime as dt, timedelta
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

capital = 100000

# Initialize NewsAPI client
NEWSAPI_KEY = "c8bdf9a6c464442398881c97355d5a9e"
try:
    newsapi = NewsApiClient(api_key=NEWSAPI_KEY)
except Exception as e:
    logger.error(f"❌ NewsAPI initialization failed: {e}. Proceeding without news sentiment.")
    newsapi = None

# Initialize VADER Sentiment Analyzer
analyzer = SentimentIntensityAnalyzer()

# Global cache for recent data
historical_buffer = None

def fetch_real_time_data(symbol, period="1d"):
    try:
        logging.info(f"Fetching real-time data for {symbol}.")
        data = yf.download(symbol, period=period, interval="1m")
        #print(data)
        if data.empty or len(data) < 30:  # Ensure at least 30 minutes of data
            logging.warning(f"Not enough data fetched for {symbol}.")
            return None
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
       # data.columns = data.columns.get_level_values(1)
        print(data.head())  
        data = add_technical_indicators(data)
        return data
    
    except Exception as e:
        logging.error(f"Error fetching data for {symbol}: {e}")
        return None

def compute_rsi(series, period=14):
    """
    Computes the Relative Strength Index (RSI) for a given price series.

    Parameters:
    - series: A Pandas Series representing closing prices.
    - period: The lookback period for RSI calculation.

    Returns:
    - A Pandas Series containing RSI values.
    """
    delta = series.diff(1)  # Calculate price changes

    gain = (delta.where(delta > 0, 0)).rolling(window=period, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period, min_periods=1).mean()

    rs = gain / (loss + 1e-10)  # Adding a small value to prevent division by zero
    rsi = 100 - (100 / (1 + rs))

    return rsi

def compute_macd(df, short_window=12, long_window=26, signal_window=9):
    """
    Computes the Moving Average Convergence Divergence (MACD) indicator.

    Parameters:
    - df: DataFrame containing stock price data.
    - short_window: Period for the short-term EMA.
    - long_window: Period for the long-term EMA.
    - signal_window: Period for the signal line.

    Returns:
    - DataFrame with MACD line and Signal line.
    """
    short_ema = df['Close'].ewm(span=short_window, adjust=False).mean()
    long_ema = df['Close'].ewm(span=long_window, adjust=False).mean()
    
    df['MACD'] = short_ema - long_ema
    df['Signal_Line'] = df['MACD'].ewm(span=signal_window, adjust=False).mean()
    
    return df


def add_technical_indicators(df):
    df = df.copy()
    
    if len(df) < 50:  # Ensure we have enough data before computing indicators
        return df  # Return unprocessed data to prevent excessive NaN rows

    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    
    # MACD
    macd_indicator = ta.trend.MACD(df['Close'])
    df['MACD'] = macd_indicator.macd()
    print("MACD1",macd_indicator.macd())
    
    # RSI
    df['RSI'] = ta.momentum.RSIIndicator(df['Close']).rsi()
    print("RSI1",ta.momentum.RSIIndicator(df['Close']).rsi())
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

    if len(df.dropna()) < 30:
        print(f"⚠️ Not enough data after adding indicators. Expected 30, got {len(df.dropna())}")
        return df  # Return unprocessed data instead of removing too many rows

    return df.dropna()



def normalize_data(df, scaler=None):
    if df.empty:  # Handle empty case
        logging.warning("⚠️ Received empty DataFrame for normalization.")
        return df, MinMaxScaler()  # Return an empty DataFrame and a fresh scaler
    
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        logging.warning("⚠️ No numeric data found in DataFrame for scaling.")
        return df, MinMaxScaler()

    scaler = MinMaxScaler()
    scaled_numeric = scaler.fit_transform(numeric_df)
    scaled_df = pd.DataFrame(scaled_numeric, columns=numeric_df.columns, index=df.index)
    return scaled_df, scaler

sentiment_cache = None

def get_news_sentiment():
    global sentiment_cache
    print("Fetching news sentiment")
    
    if sentiment_cache is not None:
        return sentiment_cache  # Return the cached sentiment if it's already fetched
    
    if newsapi is None:
        return 0.0
    
    try:
        news = newsapi.get_everything(q='NIFTY 50 OR NSE', 
                                     language='en', 
                                     sort_by='relevancy', 
                                     page_size=5,
                                     timeout=10)
        articles = news['articles']
        if not articles:
            sentiment_cache = 0.0  # Cache the sentiment
            return sentiment_cache
        
        sentiment_score = 0
        for article in articles:
            sentiment_score += analyzer.polarity_scores(article['title'])['compound']
        
        sentiment_cache = sentiment_score / len(articles)  # Cache the sentiment
        return sentiment_cache
    except Exception as e:
        print(f"❌ News API error: {e}")
        sentiment_cache = 0.0  # Cache the sentiment in case of an error
        return sentiment_cache

    
def build_xgb_features(df, historical_df=None, max_lag=10):
    df = df.copy()
    max_lag = min(max_lag, len(df) - 1)
    # 🛑 If historical data is available, append it
    if historical_df is not None and not historical_df.empty:
        df = pd.concat([historical_df, df]).drop_duplicates()

    # 🚨 Ensure we have enough rows
    if len(df) < max_lag + 1:
        print(f"❌ ERROR: Not enough data for lag features, got {len(df)} rows.")
        return pd.DataFrame()

    # Create lag features
    for lag in range(1, max_lag + 1):
        df[f'Close_Lag_{lag}'] = df['Close'].shift(lag)
    print(f"Before dropna: {df.shape}")
    print(df.isna().sum())  
    df['SMA_200'].fillna(df['SMA_200'].mean(), inplace=True)  # Replace NaN with mean (safe approach)
  # Drop NaN only after creating all lags
    print(f"After dropna: {df.shape}")
    if df.empty:
        print("❌ ERROR: XGB Feature DataFrame is empty after lag creation.")
        return pd.DataFrame()
    

    print(f"✅ XGB Feature DataFrame shape after dropna: {df.shape}")
    
    # Return only the most recent row for prediction
    return df.iloc[-1:].drop(columns=['Close'])  





def prepare_realtime_features(df, sequence_length, scaler, historical_data=None):
    if historical_data is not None:
        combined_df = pd.concat([historical_data.tail(sequence_length - 1), df])
    else:
        combined_df = df

    logging.info(f"Data before adding indicators: {combined_df.shape}")

    combined_df = add_technical_indicators(combined_df)

    if combined_df.empty:
        logging.error("❌ Combined DataFrame is empty after adding indicators. Returning None.")
        return None, None, None  # Stop execution if empty

    logging.info(f"Data after adding indicators: {combined_df.shape}")

    sentiment = get_news_sentiment()
    combined_df['News_Sentiment'] = (sentiment + 1) / 2

    normalized_df, _ = normalize_data(combined_df, scaler)
    print(normalized_df, _)

    if normalized_df.empty:
        logging.error("❌ Normalized DataFrame is empty after scaling. Returning None.")
        return None, None, None  # Stop execution if empty

    logging.info(f"Data after normalization: {normalized_df.shape}")

    latest_sequence = normalized_df.values[-sequence_length:]
    print("lastest sequence:", latest_sequence.shape)

    if latest_sequence.shape[0] < sequence_length:
        logging.warning(f"⚠️ Not enough data for LSTM input, expected {sequence_length}, got {latest_sequence.shape[0]}")
        return None, None, None  # Stop execution if not enough data

    X_realtime_lstm = latest_sequence.reshape(1, sequence_length, -1)

    xgb_features_df = build_xgb_features(normalized_df.tail(1), max_lag=10)

# Check if the dataframe is empty before proceeding
    if xgb_features_df.empty:
        logging.error("❌ XGBoost features DataFrame is empty after processing.")
        return None, None, None

    xgb_features = xgb_features_df.drop('Close', axis=1, errors='ignore').values
    return X_realtime_lstm, xgb_features, sentiment


def rescale_predictions(y_pred, df, scaler):
    n_features = df.shape[1]
    y_pred_full = y_pred_full = np.hstack((y_pred.reshape(-1, 1), np.zeros((y_pred.shape[0], n_features - 1))))
    y_pred_rescaled = scaler.inverse_transform(y_pred_full)[:, 0]
    
    print("rescaled1")
    return y_pred_rescaled

# Load trained LSTM model
model_lstm = tf.keras.models.load_model("lstm_model_version_3.h5", custom_objects={"mse": MeanSquaredError()})
logger.info("✅ LSTM model loaded successfully.")

scaler = MinMaxScaler()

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

prediction_count = 0
historical_buffer = None
predictions_df = pd.DataFrame(columns=['Timestamp', 'LSTM_Prediction', 'News_Sentiment'])

logger.info("Starting real-time prediction loop...")
while True:
    realtime_df = fetch_real_time_data("^NSEI", period="1d")
    if realtime_df is None:
        time.sleep(300)
        continue

    if historical_buffer is None:
        historical_buffer = realtime_df
    else:
        historical_buffer = pd.concat([historical_buffer, realtime_df]).tail(400)

    X_realtime_lstm, xgb_features, sentiment = prepare_realtime_features(realtime_df, sequence_length=30, scaler=scaler, historical_data=historical_buffer)

    if X_realtime_lstm is None:
        logging.error("❌ Skipping this iteration due to missing data.")
        time.sleep(60)  # Wait a minute before retrying
        continue 
    if not hasattr(scaler, 'scale_'):
        _, scaler = normalize_data(historical_buffer, scaler)
    
    print(f"Real-time feature shape: {X_realtime_lstm.shape}")
    #print(f"Columns in X_realtime_lstm: {list(X_realtime_lstm.columns)}")
    expected_features = ['Close', 'High', 'Low', 'Open', 'SMA_50', 'SMA_200', 'MACD', 'RSI', 'Stoch',
                     'Momentum', 'Upper_Band', 'Lower_Band', 'SMA_20', 'Volatility_20', 
                     'Close_Lag_1', 'Close_Lag_2', 'Close_Lag_3', 'Close_Lag_4', 'Close_Lag_5', 'News_Sentiment']

# Ensure you are working with a DataFrame before conversion

    # Convert 3D NumPy array (1, 30, 21) to 2D (30, 21)
    X_realtime_2d = X_realtime_lstm.reshape(30, 21)

    print(f"Expected features count: {len(expected_features)}")
    print(f"Actual features count in X_realtime_2d: {X_realtime_2d.shape[1]}")

    X_realtime_2d = X_realtime_2d[:, :20]  # Keep only the first 20 features
    df_X_realtime = pd.DataFrame(X_realtime_2d, columns=expected_features)
    print("Expected Features:", expected_features)
    print("Real-0 Features Shape:", X_realtime_2d.shape)


    print(df_X_realtime.shape)  # Should be (30, 21)

    print(f"Fixed Real-time feature shape: {X_realtime_lstm.shape}")

    pred_lstm = model_lstm.predict(X_realtime_lstm).flatten()
    pred_lstm_rescaled = rescale_predictions(pred_lstm, historical_buffer, scaler)
    print("columns", pred_lstm_rescaled)
    
    current_time = dt.now().strftime("%Y-%m-%d %H:%M:%S")
    new_prediction = pd.DataFrame({
        'Timestamp': [current_time],
        'LSTM_Prediction': [pred_lstm_rescaled[0]],
        'News_Sentiment': [sentiment]
    })
    predictions_df = pd.concat([predictions_df, new_prediction], ignore_index=True)
    prediction_count += 1

    logger.info(f"[{current_time}] LSTM Prediction: {pred_lstm_rescaled[0]:.2f}, News Sentiment: {sentiment:.2f}")


    def generate_signal(pred_price, last_close, rsi, macd, sentiment):
        print("RSI2",rsi)
        print("macd2",macd)
        if pred_price > last_close and rsi < 30 and macd > 0 and sentiment > 0:
            return "Buy"  # BUY
        elif pred_price < last_close and rsi > 70 and macd < 0 and sentiment < 0:
            return "Sell"  # SELL
        return "Hold"  # HOLD
    
    if pred_lstm_rescaled is not None:
        last_close_price = realtime_df['Close'].iloc[-1]
        macd = realtime_df['MACD'].iloc[-1]
        rsi = realtime_df['RSI'].iloc[-1]
        signal = generate_signal(pred_lstm_rescaled[0], last_close_price, rsi, macd, sentiment)
        current_time = dt.now().strftime("%Y-%m-%d %H:%M:%S")
        new_prediction = pd.DataFrame({'Timestamp': [current_time], 'LSTM_Prediction': [pred_lstm_rescaled[0]], 'News_Sentiment': [sentiment], 'Signal': [signal], 'Capital': [capital]})
        logger.info({'Timestamp': [current_time], 'LSTM_Prediction': [pred_lstm_rescaled[0]], 'News_Sentiment': [sentiment], 'Signal': [signal], 'Capital': [capital]})
        predictions_df = pd.concat([predictions_df, new_prediction], ignore_index=True)

    
    if prediction_count % 10 == 0:
        predictions_df.to_excel("nifty50_predictions.xlsx", index=False)
        logger.info(f"✅ Saved {prediction_count} predictions to Excel")
        predictions_df = pd.DataFrame(columns=['Timestamp', 'LSTM_Prediction', 'News_Sentiment'])

    
    time.sleep(300)

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from datetime import datetime
    import time

    # Initialize empty lists to store live data
    # timestamps = []
    # actual_prices = []
    # predicted_prices = []

    # # Set up the figure and axis
    # fig, ax = plt.subplots(figsize=(10, 5))

    # # Function to fetch live data (Replace with your real-time API calls)
    # def fetch_live_data():
    #     # Simulate getting real-time data
    #     actual_price = fetch_real_time_data("^NSEI",period="1d")["Close"].iloc[-1]   # Replace with actual market data

    #     predicted_price = pred_lstm_rescaled[0]  # Simulate predictions

    #     return datetime.now(), actual_price, predicted_price
    


    # # Update function for animation
    # def update(frame):
    #     # Get live data
    #     timestamp, actual_price, predicted_price = fetch_live_data()

    #     # Append new data
    #     timestamps.append(timestamp)
    #     actual_prices.append(actual_price)
    #     predicted_prices.append(predicted_price)

    #     # Keep only the last 50 data points for smooth plotting
    #     if len(timestamps) > 50:
    #         timestamps.pop(0)
    #         actual_prices.pop(0)
    #         predicted_prices.pop(0)

    #     # Clear the plot and redraw
    #     ax.clear()
    #     ax.plot(timestamps, actual_prices, label="Actual Price", color='blue', linestyle='solid')
    #     ax.plot(timestamps, predicted_prices, label="Predicted Price", color='red', linestyle='dashed')

    #     ax.set_xlabel("Timestamp")
    #     ax.set_ylabel("Price")
    #     ax.set_title("Live NIFTY Price Prediction")
    #     ax.legend()
    #     plt.xticks(rotation=45)

    # # Create animation (updates every 1000ms = 1 second)
    # ani = animation.FuncAnimation(fig, update, interval=1000)

    # # Show the live plot
    # plt.show()
