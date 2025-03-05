import time
import datetime
from venv import logger
import numpy as np
import pandas as pd
import yfinance as yf  # In case you need to download data in future
from sklearn.preprocessing import MinMaxScaler
import ta
import tensorflow as tf
from datetime import datetime as dt, timedelta
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import matplotlib.pyplot as plt
import optuna
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# Initialize sentiment analyzer and NewsAPI
analyzer = SentimentIntensityAnalyzer()
newsapi = NewsApiClient(api_key='c8bdf9a6c464442398881c97355d5a9e')

# =============================================================================
# 1. Data Loading
# =============================================================================
def get_nifty50_data_from_csv(csv_file="nifty_50_data_from2007_09_17_to_2025_03_26.csv"):
    """
    Loads NIFTY 50 historical data from a CSV file.
    If the CSV doesn't contain a 'Date' column, the first column is renamed to 'Date'.
    """
    try:
        df = pd.read_csv(csv_file)
        if 'Date' not in df.columns:
            df.rename(columns={df.columns[0]: 'Date'}, inplace=True)
        return df
    except FileNotFoundError:
        raise Exception(f"❌ CSV file '{csv_file}' not found.")
    except Exception as e:
        raise Exception(f"❌ Error processing CSV file: {e}")

# Change the CSV path as needed
df_raw = get_nifty50_data_from_csv("nifty_50_data_from2007_09_17_to_2025_03_26.csv")
print("Raw Data Head:")
print(df_raw.head())

# =============================================================================
# 2. Feature Engineering & Reordering Columns
# =============================================================================
def add_technical_indicators(df):
    print("add_tech_ind:")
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

df_features = add_technical_indicators(df_raw.copy())

# Adding sentiment feature from news data
sentiment_cache = None  # Variable to cache the sentiment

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


# Adding sentiment score to each row
news_sentiment = get_news_sentiment()  # Fetch once
df_features['News_Sentiment'] = news_sentiment  # Set the same sentiment for all rows

# Ensure 'Close' is the first column
cols = df_features.columns.tolist()
if 'Close' in cols:
    cols.remove('Close')
    cols.insert(0, 'Close')
    df_features = df_features[cols]
print("Columns after reordering:")
print(df_features.columns.tolist())

# =============================================================================
# 3. Data Normalization
# =============================================================================
def normalize_data(df):
    numeric_df = df.select_dtypes(include=[np.number])
    scaler = MinMaxScaler()
    scaled_numeric = scaler.fit_transform(numeric_df)
    scaled_df = pd.DataFrame(scaled_numeric, columns=numeric_df.columns, index=df.index)
    return scaled_df, scaler
print("sentiment")
df_normalized, scaler = normalize_data(df_features)
print("Effective data shape:", df_normalized.shape)

# =============================================================================
# 4. LSTM Pipeline: Create Sequences for Time Series
# =============================================================================
def create_sequences(data, sequence_length):
    sequences, labels = [], []
    for i in range(len(data) - sequence_length):
        sequences.append(data[i:i + sequence_length])
        # Assumes 'Close' is column 0
        labels.append(data[i + sequence_length, 0])
    return np.array(sequences), np.array(labels)

# Set sequence length for LSTM
sequence_length = 30
train_size_lstm = int(len(df_normalized) * 0.8)
train_data_lstm = df_normalized.values[:train_size_lstm]
test_data_lstm  = df_normalized.values[train_size_lstm:]
X_train, y_train = create_sequences(train_data_lstm, sequence_length)
X_test, y_test   = create_sequences(test_data_lstm, sequence_length)
print("LSTM X_train shape:", X_train.shape)  # Expected: (num_samples, 30, num_features)

# =============================================================================
# 8. LSTM Model Building, Training, and Early Stopping
# =============================================================================
def build_lstm_model(sequence_length, feature_count):
    model = Sequential([
        Bidirectional(LSTM(128, return_sequences=True), input_shape=(sequence_length, feature_count)),
        Dropout(0.3),
        Bidirectional(LSTM(128, return_sequences=False)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
    return model

model_lstm = build_lstm_model(sequence_length, X_train.shape[2])
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model_lstm.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=1,
    callbacks=[early_stop]
)
print(f"LSTM model input shape training: {model_lstm.input_shape}")
y_pred_lstm = model_lstm.predict(X_test)
model_lstm.save("lstm_model_version_3.h5")

# =============================================================================
# 9. Rescale Predictions Back to Original Scale
# =============================================================================
def rescale_predictions(y_pred, y_true, df, scaler):
    n_features = df.shape[1]
    # Append zeros for remaining features to allow inverse scaling
    y_pred_full = np.hstack((y_pred.reshape(-1, 1), np.zeros((y_pred.shape[0], n_features - 1))))
    y_true_full = np.hstack((y_true.reshape(-1, 1), np.zeros((y_true.shape[0], n_features - 1))))
    y_pred_rescaled = scaler.inverse_transform(y_pred_full)[:, 0]
    y_true_rescaled = scaler.inverse_transform(y_true_full)[:, 0]
    return y_pred_rescaled, y_true_rescaled

y_pred_lstm_rescaled, y_test_rescaled = rescale_predictions(y_pred_lstm, y_test, df_normalized, scaler)

# =============================================================================
# 10. Evaluation and Plotting
# =============================================================================
mae_lstm = mean_absolute_error(y_test_rescaled, y_pred_lstm_rescaled)
mse_lstm = mean_squared_error(y_test_rescaled, y_pred_lstm_rescaled)
rmse_lstm = np.sqrt(mse_lstm)
print(f"LSTM - MAE: {mae_lstm}, MSE: {mse_lstm}, RMSE: {rmse_lstm}")

plt.figure(figsize=(12, 5))
plt.plot(y_test_rescaled, label='Actual Prices (LSTM)', color='blue')
plt.plot(y_pred_lstm_rescaled, label='Predicted Prices (LSTM)', linestyle='dashed', color='red')
plt.title("NIFTY 50 - Actual vs. Predicted Prices")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.show()
