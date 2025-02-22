import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import ta
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import zscore

def get_nifty50_data():
    try:
        df = yf.download('^NSEI', start='1994-01-01', end='2025-02-21', interval='1d')
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        return df
    except Exception as e:
        print(f"Error downloading data: {e}")
        return None

def add_technical_indicators(df):
    # Use pandas Series directly from DataFrame
    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume']
    
    # Price-based indicators
    df['SMA_20'] = close.rolling(window=20).mean()
    df['EMA_50'] = close.ewm(span=50, adjust=False).mean()
    
    # MACD fix
    macd_indicator = ta.trend.MACD(close)
    df['MACD'] = macd_indicator.macd()
    
    df['RSI'] = ta.momentum.RSIIndicator(close).rsi()
    
    # Volatility indicators
    bb = ta.volatility.BollingerBands(close)
    df['BB_Width'] = (bb.bollinger_hband() - bb.bollinger_lband()) / bb.bollinger_mavg()
    df['ATR'] = ta.volatility.AverageTrueRange(high, low, close).average_true_range()
    
    # Volume indicators
    df['OBV'] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
    
    # Momentum indicators
    df['ROC'] = ta.momentum.ROCIndicator(close).roc()
    
    # Lagged features with returns
    for lag in range(1, 4):
        df[f'Return_Lag_{lag}'] = close.pct_change(periods=lag).shift(lag)
    
    # Remove outliers using z-score on numerical columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df = df[(np.abs(zscore(df[numeric_cols])) < 3).all(axis=1)]
    
    return df.dropna()

def preprocess_data(df):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df)
    return scaled_data, scaler

def create_sequences(data, seq_length, target_col_idx=3):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(data[i + seq_length, target_col_idx])
    return np.array(X), np.array(y)

def build_lstm_model(sequence_length, feature_count):
    model = Sequential([
        Bidirectional(LSTM(128, return_sequences=True, kernel_regularizer=tf.keras.regularizers.l2(0.01)),
                     input_shape=(sequence_length, feature_count)),
        BatchNormalization(),
        Dropout(0.2),
        Bidirectional(LSTM(64, return_sequences=False)),
        BatchNormalization(),
        Dropout(0.2),
        Dense(32, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01)),
        Dense(1)
    ])
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    model.compile(optimizer=optimizer, loss='mse')
    return model

def train_xgb_model(X_train, y_train, X_test):
    xgb_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method='hist',
        random_state=42
    )
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    xgb_model.fit(X_train_flat, y_train)
    return xgb_model, X_test_flat

# Main execution
df_raw = get_nifty50_data()
if df_raw is None:
    raise ValueError("Failed to load data")

df = add_technical_indicators(df_raw.copy())
scaled_data, scaler = preprocess_data(df)

sequence_length = 60
train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

X_train, y_train = create_sequences(train_data, sequence_length)
X_test, y_test = create_sequences(test_data, sequence_length)

early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
lr_reducer = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)

lstm_model = build_lstm_model(sequence_length, X_train.shape[2])
history = lstm_model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stopping, lr_reducer],
    verbose=1
)

xgb_model, X_test_flat = train_xgb_model(X_train, y_train, X_test)

y_pred_lstm = lstm_model.predict(X_test)
y_pred_xgb = xgb_model.predict(X_test_flat)
y_pred_ensemble = 0.6 * y_pred_lstm.flatten() + 0.4 * y_pred_xgb

def rescale_predictions(y_pred, y_test, scaler, feature_dim):
    dummy = np.zeros((len(y_pred), feature_dim))
    dummy[:, 3] = y_pred
    y_pred_rescaled = scaler.inverse_transform(dummy)[:, 3]
    
    dummy = np.zeros((len(y_test), feature_dim))
    dummy[:, 3] = y_test
    y_test_rescaled = scaler.inverse_transform(dummy)[:, 3]
    return y_pred_rescaled, y_test_rescaled

y_pred_lstm_rescaled, y_test_rescaled = rescale_predictions(y_pred_lstm.flatten(), y_test, scaler, df.shape[1])
y_pred_xgb_rescaled, _ = rescale_predictions(y_pred_xgb, y_test, scaler, df.shape[1])
y_pred_ensemble_rescaled, _ = rescale_predictions(y_pred_ensemble, y_test, scaler, df.shape[1])

def print_metrics(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    print(f"{model_name} - MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}%")

print_metrics(y_test_rescaled, y_pred_lstm_rescaled, "LSTM")
print_metrics(y_test_rescaled, y_pred_xgb_rescaled, "XGBoost")
print_metrics(y_test_rescaled, y_pred_ensemble_rescaled, "Ensemble")

plt.figure(figsize=(15, 7))
plt.plot(y_test_rescaled, label='Actual Prices', color='blue')
plt.plot(y_pred_lstm_rescaled, label='LSTM Predictions', color='red', alpha=0.7)
plt.plot(y_pred_xgb_rescaled, label='XGBoost Predictions', color='green', alpha=0.7)
plt.plot(y_pred_ensemble_rescaled, label='Ensemble Predictions', color='purple', alpha=0.7)
plt.title("NIFTY 50 Price Prediction")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss During Training')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()