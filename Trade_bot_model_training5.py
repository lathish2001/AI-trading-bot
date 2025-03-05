import time
import datetime
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import ta
import shap
import tensorflow as tf
from datetime import datetime as dt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import matplotlib.pyplot as plt
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
 
# Initialize sentiment analyzer and NewsAPI
analyzer = SentimentIntensityAnalyzer()
newsapi = NewsApiClient(api_key='c8bdf9a6c464442398881c97355d5a9e')

def get_nifty50_data_from_csv(csv_file="NIFTY 50-04-03-2024-to-04-03-2025.csv"):
    df = pd.read_csv(csv_file)
    if 'Date' not in df.columns:
        df.rename(columns={df.columns[0]: 'Date'}, inplace=True)
    return df

def add_technical_indicators(df):
    df = df.copy()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    df['MACD'] = ta.trend.MACD(df['Close']).macd()
    df['RSI'] = ta.momentum.RSIIndicator(df['Close']).rsi()
    df['Stoch'] = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close']).stoch()
    df['Momentum'] = ta.momentum.ROCIndicator(df['Close']).roc()
    df['Upper_Band'] = ta.volatility.BollingerBands(df['Close']).bollinger_hband()
    df['Lower_Band'] = ta.volatility.BollingerBands(df['Close']).bollinger_lband()
    df['OBV'] = ta.volume.OnBalanceVolumeIndicator(df['Close'], df['Volume']).on_balance_volume()
    df['CMF'] = ta.volume.ChaikinMoneyFlowIndicator(df['High'], df['Low'], df['Close'], df['Volume']).chaikin_money_flow()
    df['Money Flow Multiplier'] = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low'])
    df['Money Flow Volume'] = df['Money Flow Multiplier'] * df['Volume']
    df['ADL'] = df['Money Flow Volume'].cumsum()
    df['ATR'] = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close']).average_true_range()
    df['Stop_Loss'] = df['Close'] - (1.5 * df['ATR'])
    df['Take_Profit'] = df['Close'] + (2 * df['ATR'])
    df.dropna(inplace=True)
    return df

def get_news_sentiment_per_date(date):
    try:
        news = newsapi.get_everything(q='NIFTY 50 OR NSE', language='en', from_param=date, to=date, sort_by='relevancy', page_size=5)
        articles = news['articles']
        if not articles:
            return 0.0
        sentiment_score = sum(analyzer.polarity_scores(article['title'])['compound'] for article in articles)
        return sentiment_score / len(articles)
    except:
        return 0.0

df_raw = get_nifty50_data_from_csv()
df_features = add_technical_indicators(df_raw.copy())
df_features['News_Sentiment'] = df_features['Date'].apply(get_news_sentiment_per_date)

def normalize_data(df):
    scaler = MinMaxScaler()
    numeric_cols = df.select_dtypes(include=[np.number]).columns  # Ensure only numeric columns are selected
    df_scaled = pd.DataFrame(scaler.fit_transform(df[numeric_cols]), columns=numeric_cols, index=df.index)

    return df_scaled, scaler

df_normalized, scaler = normalize_data(df_features)

def create_sequences(data, sequence_length):
    sequences, labels = [], []
    for i in range(len(data) - sequence_length):
        sequences.append(data[i:i + sequence_length])
        labels.append(data[i + sequence_length, 0])
    return np.array(sequences), np.array(labels)

sequence_length = 30
train_size = int(len(df_normalized) * 0.8)
X_train, y_train = create_sequences(df_normalized.values[:train_size], sequence_length)
X_test, y_test = create_sequences(df_normalized.values[train_size:], sequence_length)

def build_lstm_model(sequence_length, feature_count):
    model = Sequential([
        Bidirectional(LSTM(256, return_sequences=True), input_shape=(sequence_length, feature_count)),
        Dropout(0.3),
        Bidirectional(LSTM(256, return_sequences=False)),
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

y_pred_lstm = model_lstm.predict(X_test)

def rescale_predictions(y_pred, y_true, scaler):
    y_pred_rescaled = scaler.inverse_transform(np.hstack((y_pred.reshape(-1, 1), np.zeros((y_pred.shape[0], scaler.scale_.shape[0] - 1)))))[:, 0]
    y_true_rescaled = scaler.inverse_transform(np.hstack((y_true.reshape(-1, 1), np.zeros((y_true.shape[0], scaler.scale_.shape[0] - 1)))))[:, 0]
    return y_pred_rescaled, y_true_rescaled

y_pred_rescaled, y_test_rescaled = rescale_predictions(y_pred_lstm, y_test, scaler)

# import LSTMWrapper
# wrapped_model = LSTMWrapper.LSTMWrapper(model_lstm)

# tf.keras.backend.clear_session()
# tf.compat.v1.enable_eager_execution()  # ✅ Enables eager execution for TensorFlow

# # Convert training data to NumPy if not already
# X_train_np = np.array(X_train)
# X_test_np = np.array(X_test)

# def model_predict(X):
#     # Convert to NumPy if needed
#     if isinstance(X, tf.Tensor):
#         X = X.numpy()  # Convert TensorFlow tensor to NumPy array

#     X = np.array(X, dtype=np.float32)  # Ensure NumPy format

#     # If model expects 3D input (for LSTMs), reshape accordingly
#     if len(X.shape) == 2 and wrapped_model.model.input_shape[1] is not None:
#         expected_timesteps = wrapped_model.model.input_shape[1]
#         expected_features = wrapped_model.model.input_shape[2]
#         X = X.reshape((X.shape[0], expected_timesteps, expected_features))

#     predictions = wrapped_model.model.predict(X)
    
#     return predictions  # Do not flatten if model outputs multiple values

# # Take a small subset for SHAP explainer
# X_background = X_train_np[:50]
# X_background = np.array(X_background, dtype=np.float32)  # Ensure it's a NumPy array

# # ✅ Use safe function reference
# explainer = shap.KernelExplainer(model_predict, X_background)

# X_test_np = np.array(X_test_np, dtype=np.float32)

# if len(X_test_np.shape) > 2:
#     X_test_np = X_test_np.reshape(X_test_np.shape[0], -1)  # Flatten to (samples, features)

# print("Final X_test_np shape:", X_test_np.shape)

# # Compute SHAP values
# shap_values = explainer.shap_values(X_test_np)
#   # Flatten X_test
# shap.summary_plot(shap_values, df_features.columns, show=False)
plt.figure(figsize=(12, 5))
plt.plot(y_test_rescaled, label='Actual Prices', color='blue')
plt.plot(y_pred_rescaled, label='Predicted Prices', linestyle='dashed', color='red')
plt.title("NIFTY 50 - Actual vs. Predicted Prices")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.show()
