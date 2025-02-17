import finnhub
from transformers import pipeline
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import ccxt
import time

# Initialize the Finnhub client with your API key
finnhub_client = finnhub.Client(api_key='ctl4gvpr01qn6d7k4b60ctl4gvpr01qn6d7k4b6g')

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

# Step 3: Compute Technical Indicators (SMA, RSI, etc.)
def compute_technical_indicators(data):
    data['SMA'] = data['close'].rolling(window=14).mean()
    data['RSI'] = 100 - (100 / (1 + (data['close'].diff().gt(0).rolling(window=14).sum() / 14)))
    return data[['SMA', 'RSI']].iloc[-1]

# Step 4: Train Machine Learning Model (Random Forest)
def train_model(data):
    X = data[['SMA', 'RSI']]
    y = np.where(data['close'].shift(-1) > data['close'], 1, 0)
    model = RandomForestClassifier()
    model.fit(X, y)
    return model

# Step 5: Make Predictions Based on Features
def predict_trends(model, features):
    return model.predict([features])[0]

# Step 6: Execute Trades
def execute_trade(symbol, side, amount):
    if side == 'buy':
        exchange.create_market_buy_order(symbol, amount)
    elif side == 'sell':
        exchange.create_market_sell_order(symbol, amount)

# Main Loop
def run_bot():
    company_symbols = ['AAPL', 'GOOGL', 'AMZN', 'TSLA', 'MSFT', 'META']
    news_sentiment = fetch_news_sentiment(company_symbols)
    
    # Train the model with historical data
    historical_data = fetch_historical_data('BTC/USDT', '1h')
    model = train_model(historical_data)  

    while True:
        try:
            data = fetch_historical_data('BTC/USDT', '1h')
            features = compute_technical_indicators(data)
            prediction = predict_trends(model, features)
            
            # Get sentiment for AAPL as an example
            sentiment_score = np.mean([article['Score'] for article in news_sentiment['AAPL']])  # Example for AAPL

            if prediction == 1 and sentiment_score > 0.5:
                print(f"Buying {symbol} based on prediction and sentiment score: {sentiment_score}")
                execute_trade('BTC/USDT', 'buy', trade_amount)
            elif prediction == 0 and sentiment_score < -0.5:
                print(f"Selling {symbol} based on prediction and sentiment score: {sentiment_score}")
                execute_trade('BTC/USDT', 'sell', trade_amount)

            time.sleep(3600)  # Run every hour
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(60)

run_bot()
