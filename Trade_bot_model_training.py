import yfinance as yf
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

# 📌 Step 1: Load NIFTY 50 Data
def load_nifty50_data(symbol="^NSEI", start="2010-01-01", end="2024-01-01"):
    df = yf.download(symbol, start=start, end=end)
    df = df[['Close']]  # Only closing prices
    return df

# 📌 Step 2: Feature Scaling & Data Preprocessing
def prepare_data(df, sequence_length=50):
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_scaled = scaler.fit_transform(df)

    X, y = [], []
    for i in range(len(df_scaled) - sequence_length):
        X.append(df_scaled[i:i + sequence_length])
        y.append(df_scaled[i + sequence_length])

    return np.array(X), np.array(y), scaler

# 📌 Step 3: Define the LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])  # Get last output for prediction

# 📌 Step 4: Train the Model and Save It
def train_model(X_train, y_train, epochs=50, batch_size=32, learning_rate=0.001, save_path="nifty50_lstm.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = LSTMModel().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
    
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.6f}")

    # ✅ Save the trained model
    torch.save(model.state_dict(), save_path)
    print(f"Model saved as {save_path}")

    return model

# 📌 Step 5: Load the Trained Model
def load_trained_model(model_path="nifty50_lstm.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()  # Set to evaluation mode
    print(f"Loaded model from {model_path}")
    return model

# 📌 Step 6: Evaluate Model Performance
def evaluate_model(model, X_test, y_test, scaler):
    model.eval()
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    
    with torch.no_grad():
        y_pred = model(X_test_tensor).cpu().numpy()
    
    y_pred_rescaled = scaler.inverse_transform(y_pred)
    y_test_rescaled = scaler.inverse_transform(y_test)

    rmse = np.sqrt(mean_squared_error(y_test_rescaled, y_pred_rescaled))
    print(f"Test RMSE: {rmse:.4f}")

    return y_pred_rescaled, y_test_rescaled

# 📌 Step 7: Plot Actual vs Predicted Prices
def plot_predictions(y_pred, y_test):
    plt.figure(figsize=(12, 6))
    plt.plot(y_test, label="Actual Prices", color="blue")
    plt.plot(y_pred, label="Predicted Prices", color="red", linestyle="dashed")
    plt.xlabel("Time")
    plt.ylabel("NIFTY 50 Close Price")
    plt.legend()
    plt.title("NIFTY 50 - Actual vs. Predicted Prices")
    plt.show()

# 📌 Step 8: Live Trading Prediction (Fyers API Ready)
def predict_next_day(model, last_sequence, scaler):
    model.eval()
    last_sequence_tensor = torch.tensor(last_sequence, dtype=torch.float32).unsqueeze(0)  # Add batch dimension

    with torch.no_grad():
        predicted = model(last_sequence_tensor).cpu().numpy()

    predicted_price = scaler.inverse_transform(predicted)[0][0]
    return predicted_price

# 📌 Run the Model
df = load_nifty50_data()
X, y, scaler = prepare_data(df)

# Split into training & test sets
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Train and save model
model = train_model(X_train, y_train)

# Load and test model
model = load_trained_model()
y_pred, y_test_actual = evaluate_model(model, X_test, y_test, scaler)
plot_predictions(y_pred, y_test_actual)

# Predict next day's price
last_sequence = X[-1]
next_day_price = predict_next_day(model, last_sequence, scaler)
print(f"Predicted NIFTY 50 Closing Price for Next Day: {next_day_price:.2f}")
