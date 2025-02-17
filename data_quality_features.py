
import logging
import talib
import talib as ta


# Setup logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# Function to calculate MACD
def calculate_macd(data, fastperiod=12, slowperiod=26, signalperiod=9):
    try:
        close_prices = data['Close'].values  # Ensure it's a NumPy array
        macd, macdsignal, macdhist = talib.MACD(close_prices, fastperiod, slowperiod, signalperiod)
        return macd, macdsignal, macdhist
    except Exception as e:
        logging.error(f"Error in MACD calculation: {e}")
        return None, None, None

# Function to calculate RSI
def calculate_rsi(data, period=14):
    try:
        close_prices = data['Close'].values  # Ensure it's a NumPy array
        rsi = talib.RSI(close_prices, timeperiod=period)
        return rsi
    except Exception as e:
        logging.error(f"Error in RSI calculation: {e}")
        return None

# Function to add technical indicators to data
def add_technical_indicators(data):
    try:
        macd, macdsignal, macdhist = calculate_macd(data)
        rsi = calculate_rsi(data)
        data['MACD'] = macd
        data['Signal'] = macdsignal
        data['Histogram'] = macdhist
        data['RSI'] = rsi
        data['AvgVolume'] = data['Volume'].rolling(window=14).mean()
        data['ATR'] = talib.ATR(data['High'], data['Low'], data['Close'], timeperiod=14)
        data['SlowK'], data['SlowD'] = talib.STOCH(data['High'], data['Low'], data['Close'])
        data['UpperBand'], data['MiddleBand'], data['LowerBand'] = talib.BBANDS(data['Close'], timeperiod=20)
        data = data.dropna()  # Remove rows with NaN values
        return data
    except Exception as e:
        logging.error(f"Error adding technical indicators: {e}")
        return None

import yfinance as yf

def fetch_data(symbol):
    """
    Fetch historical stock data for the given symbol.
    
    Args:
        symbol (str): Stock ticker symbol (e.g., "^NSEI" for Nifty 50)
    
    Returns:
        pd.DataFrame: Historical data with OHLC (Open, High, Low, Close)
    """
    data = yf.download(symbol, period='1y', interval='1d')
    return data

