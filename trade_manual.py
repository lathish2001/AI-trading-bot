import os
import finnhub
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import ccxt
from transformers import pipeline
import time
import logging

# Initialize logging
logging.basicConfig(level=logging.INFO)

# Initialize the Finnhub client with your API key (use environment variable for security)
finnhub_client = finnhub.Client(api_key=os.getenv('ctl4gvpr01qn6d7k4b60ctl4gvpr01qn6d7k4b6g'))

# Initialize the sentiment analysis pipeline
sentiment_analyzer = pipeline('sentiment-analysis')

# Initialize Binance exchange
exchange = ccxt.binance()

# Parameters for the bot
symbol = 'BTC/USDT'  # Trading pair
timeframe = '1h'  # Timeframe (1m, 5m, 1h, 1d, etc.)
limit = 100  # Number of candlesticks to fetch
trade_amount = 0.01  # Amount to trade

# Step 1: Fetch Historical Data
def fetch_historical_data(symbol, timeframe, limit=100):
    bars = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

# Step 2: Fetch News and Perform Sentiment Analysis
def fetch_news_sentiment(symbols):
    news_data = {}
    for symbol in symbols:
        news = finnhub_client.company_news(symbol, _from='2024-12-01', to='2024-12-24')
        news_details = []
        for article in news:
            headline = article['headline']
            sentiment = sentiment_analyzer(headline)[0]
            sentiment_details = {
                'Headline': headline,
                'Sentiment': sentiment['label'],
                'Score': sentiment['score']
            }
            news_details.append(sentiment_details)
        news_data[symbol] = news_details
    return news_data

# Step 3: Compute Technical Indicators (SMA, RSI, MACD, etc.)
def compute_technical_indicators(data):
    # Calculating SMA (Simple Moving Average)
    data['SMA'] = data['close'].rolling(window=14).mean()

    # Calculating RSI (Relative Strength Index)
    delta = data['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))

    # Calculating MACD (Moving Average Convergence Divergence)
    data['MACD'] = data['close'].ewm(span=12, adjust=False).mean() - data['close'].ewm(span=26, adjust=False).mean()

    # Signal line for MACD
    data['Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    data['Bollinger_MA'] = data['close'].rolling(window=20).mean()
    data['Bollinger_Upper'] = data['Bollinger_MA'] + 2 * data['close'].rolling(window=20).std()
    data['Bollinger_Lower'] = data['Bollinger_MA'] - 2 * data['close'].rolling(window=20).std()

    # Removing NaN values caused by rolling calculations
    data = data.dropna(subset=['SMA', 'RSI', 'MACD', 'Signal', 'Bollinger_Upper', 'Bollinger_Lower'])
    
    # Only return the numeric columns needed for the model (no 'timestamp')
    return data[['open', 'high', 'low', 'close', 'volume', 'SMA', 'RSI', 'MACD', 'Signal', 'Bollinger_Upper', 'Bollinger_Lower']]

# Train the model with historical data
def train_model(data):
    data = data.dropna()  # Drop rows with NaN values

    # Select relevant features (ensure this is 2D)
    X = data[['SMA', 'RSI', 'MACD', 'Signal', 'Bollinger_Upper', 'Bollinger_Lower']]  # Features
    y = data['close'].shift(-1).dropna()  # Predict next closing price
    
    # Ensure X and y are aligned (drop rows where either has NaN)
    X = X.iloc[:-1]  # Remove last row from X to match y's length

    # Debug: Check the shapes of X and y
    logging.info(f"X shape: {X.shape}, y shape: {y.shape}")

    # Convert X to numpy array if it's still a DataFrame
    X = X.values
    y = y.values

    # Ensure y is a 1D numpy array
    if len(y.shape) != 1:
        raise ValueError(f"Expected 1D array for y, but got shape {y.shape}")

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # Initialize and train the model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    return model

# Step 5: Make Predictions Based on Features
def predict_price(model, features):
    features = np.array(features).reshape(1, -1)  # Ensure features are 2D when passed to the model
    return model.predict(features)[0]

# Step 6: Execute Trades (Buy/Sell)
def execute_trade(symbol, side, amount):
    if side == 'buy':
        exchange.create_market_buy_order(symbol, amount)
    elif side == 'sell':
        exchange.create_market_sell_order(symbol, amount)

# Step 7: Get News Sentiment (Average Score)
def get_news_sentiment_score(news_sentiment, symbol):
    sentiment_scores = [article['Score'] for article in news_sentiment.get(symbol, [])]
    if sentiment_scores:
        return np.mean(sentiment_scores)
    return 0  # Default to 0 if no sentiment data is available

# Main Loop
def run_bot():
    company_symbols = ['AAPL', 'GOOGL', 'AMZN', 'TSLA', 'MSFT', 'META']
    news_sentiment = fetch_news_sentiment(company_symbols)
    
    # Train the model with historical data
    historical_data = fetch_historical_data('BTC/USDT', '1h')
    technical_indicators = compute_technical_indicators(historical_data)
    model = train_model(technical_indicators)  

    while True:
        try:
            # Fetch most recent data
            data = fetch_historical_data('BTC/USDT', '1h')
            features = compute_technical_indicators(data)
            
            # Get price prediction for the next hour
            predicted_price = predict_price(model, features)
            logging.info(f"Predicted next price for {symbol}: {predicted_price}")
            
            # Get sentiment for AAPL as an example (adjust as needed for other companies)
            sentiment_score = get_news_sentiment_score(news_sentiment, 'AAPL')
            logging.info(f"Sentiment score for AAPL: {sentiment_score}")
            
            # Decision Logic: Buy if predicted price is higher than current price, sell if lower, and sentiment is positive
            current_price = data['close'].iloc[-1]
            if predicted_price > current_price and sentiment_score > 0.5:
                logging.info(f"Buying {symbol} based on prediction and sentiment score: {sentiment_score}")
                execute_trade('BTC/USDT', 'buy', trade_amount)
            elif predicted_price < current_price and sentiment_score < -0.5:
                logging.info(f"Selling {symbol} based on prediction and sentiment score: {sentiment_score}")
                execute_trade('BTC/USDT', 'sell', trade_amount)

            time.sleep(3600)  # Run every hour
        except Exception as e:
            logging.error(f"Error: {e}")
            time.sleep(60)

# Start the bot
run_bot()
