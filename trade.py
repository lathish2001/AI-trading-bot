import ccxt
import pandas as pd

# Initialize Binance exchange
exchange = ccxt.binance()

# Parameters
symbol = 'BTC/USDT'  # Trading pair
timeframe = '1h'  # Timeframe (1m, 5m, 1h, 1d, etc.)
limit = 100  # Number of candlesticks to fetch

# Fetch historical data
def fetch_historical_data(symbol, timeframe, limit=100):
    bars = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    # Convert to a DataFrame
    df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    # Convert timestamp to human-readable format
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

# Fetch data and display
data = fetch_historical_data(symbol, timeframe, limit)
print(data.head())
