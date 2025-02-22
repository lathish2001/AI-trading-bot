import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import ta
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from sklearn.model_selection import RandomizedSearchCV
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor, plot_importance

# Function to get NIFTY 50 data
def get_nifty50_data():
    df = yf.download('^NSEI', start='1994-01-01', end='2024-01-01', interval='1d')
    df = df[['Close']].dropna()
    return df

# Feature Engineering
def add_technical_indicators(df):
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    df['MACD'] = ta.trend.MACD(df['Close'].squeeze()).macd().values.flatten()
    df['RSI'] = ta.momentum.RSIIndicator(df['Close'].squeeze()).rsi().values.flatten()
    bb = ta.volatility.BollingerBands(df['Close'].squeeze())
    df['Upper_Band'] = bb.bollinger_hband().values.flatten()
    df['Middle_Band'] = bb.bollinger_mavg().values.flatten()
    df['Lower_Band'] = bb.bollinger_lband().values.flatten()
    
    for lag in range(1, 6):
        df[f'Close_Lag_{lag}'] = df['Close'].shift(lag)
    
    df = df.dropna()
    return df

# Normalize Data
def normalize_data(df):
    scaler = MinMaxScaler()
    df[df.columns] = scaler.fit_transform(df)
    return df, scaler

# Create sequences for LSTM
# Function to create LSTM sequences
def create_sequences(data, sequence_length):
    sequences, labels = [], []
    for i in range(len(data) - sequence_length):
        sequences.append(data[i:i + sequence_length])
        labels.append(data[i + sequence_length, 0])  # Assuming 'Close' is the first column
    return np.array(sequences), np.array(labels)

# Load raw data
df_raw = get_nifty50_data()
df = add_technical_indicators(df_raw.copy())  # Only apply once

# Step 1: Normalize Data (Only Training Data)
scaler = MinMaxScaler()
train_size = int(len(df) * 0.8)

df.iloc[:train_size] = scaler.fit_transform(df.iloc[:train_size])  # Fit on train
df.iloc[train_size:] = scaler.transform(df.iloc[train_size:])  # Transform test

# Prepare LSTM Data
sequence_length = 60
train_data = df[:train_size].values
test_data = df[train_size:].values

X_train, y_train = create_sequences(train_data, sequence_length)
X_test, y_test = create_sequences(test_data, sequence_length)

# Prepare XGBoost Data (No Sequential Processing)
X_train_xgb = df.iloc[:train_size].drop(columns=['Close']).values
y_train_xgb = df.iloc[:train_size]['Close'].values
X_test_xgb = df.iloc[train_size:].drop(columns=['Close']).values
y_test_xgb = df.iloc[train_size:]['Close'].values

# Hyperparameter Grid for XGBoost
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'reg_lambda': [1, 5, 10],
    'min_child_weight': [1, 3, 5]
}

# Run RandomizedSearchCV
model_xgb = XGBRegressor()
random_search = RandomizedSearchCV(
    model_xgb,
    param_distributions=param_grid,
    n_iter=10,  # Reduce iterations
    cv=3,  
    scoring='neg_mean_absolute_error',
    verbose=2,
    random_state=42,
    n_jobs=-1
)
random_search.fit(X_train_xgb, y_train_xgb)

# Best Model After Tuning
best_model_xgb = random_search.best_estimator_
target_col = ('Close', '^NSEI')  # Define target column as a tuple

X_train_xgb = df.drop(columns=[target_col]).iloc[:train_size]  
y_train_xgb = df[target_col].iloc[:train_size]
X_test_xgb = df.drop(columns=[target_col]).iloc[train_size:]
y_test_xgb = df[target_col].iloc[train_size:]


best_model_xgb.fit(X_train_xgb, y_train_xgb)

# Make Predictions
y_pred_xgb = best_model_xgb.predict(X_test_xgb)
df.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in df.columns]
print(df.columns)  # Check the new column names

feature_names = df.drop(columns=['Close_^NSEI']).columns  # Exclude target column
  # Exclude target column
# Plot Feature Importance again
plt.figure(figsize=(8, 6))
plot_importance(best_model_xgb)
plt.show()


# Build LSTM Model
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
model_lstm.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test))
y_pred_lstm = model_lstm.predict(X_test)

# Rescale Predictions
def rescale_predictions(y_pred, y_test, df, scaler):
    y_pred_rescaled = scaler.inverse_transform(np.hstack((y_pred.reshape(-1,1), np.zeros((y_pred.shape[0], df.shape[1] - 1)))))[:, 0]
    y_test_rescaled = scaler.inverse_transform(np.hstack((y_test.reshape(-1,1), np.zeros((y_test.shape[0], df.shape[1] - 1)))))[:, 0]
    return y_pred_rescaled, y_test_rescaled

y_pred_lstm_rescaled, y_test_rescaled = rescale_predictions(y_pred_lstm, y_test, df, scaler)
y_pred_xgb_rescaled = y_pred_xgb  

print("XGBoost Predictions (First 10):", y_pred_xgb_rescaled[:10])
print("LSTM Predictions (First 10):", y_pred_lstm_rescaled[:10])
print("Actual Prices (First 10):", y_test_rescaled[:10])

mae_lstm = mean_absolute_error(y_test_rescaled, y_pred_lstm_rescaled)
mse_lstm = mean_squared_error(y_test_rescaled, y_pred_lstm_rescaled)
rmse_lstm = np.sqrt(mse_lstm)
print(f"LSTM - MAE: {mae_lstm}, MSE: {mse_lstm}, RMSE: {rmse_lstm}")

mae_xgb = mean_absolute_error(y_test_rescaled, y_pred_xgb_rescaled)
mse_xgb = mean_squared_error(y_test_rescaled, y_pred_xgb_rescaled)
rmse_xgb = np.sqrt(mse_xgb)
print(f"XGBoost - MAE: {mae_xgb}, MSE: {mse_xgb}, RMSE: {rmse_xgb}")

plt.figure(figsize=(12,5))
plt.plot(y_test_rescaled, label='Actual Prices', color='blue')
plt.plot(y_pred_lstm_rescaled, label='Predicted Prices (LSTM)', linestyle='dashed', color='red')
plt.plot(y_pred_xgb_rescaled, label='Predicted Prices (XGBoost)', linestyle='dotted', color='green')
plt.title("NIFTY 50 - Actual vs. Predicted Prices")
plt.xlabel("Time")
plt.ylabel("NIFTY 50 Close Price")
plt.legend()
plt.show()
