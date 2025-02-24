import time
import logging
import joblib
import yfinance as yf
import talib
import pandas as pd
from fyers_api import fyersModel
from sklearn.ensemble import RandomForestClassifier

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TradingBot:
    def __init__(self, fyers_api, model_path='updated_model.pkl'):
        self.fyers = fyers_api
        self.model = self.load_model(model_path)
        
    def load_model(self, model_path):
        try:
            model = joblib.load(model_path)
            logging.info("Model loaded successfully.")
            return model
        except Exception as e:
            logging.error(f"Failed to load model: {e}")
            return RandomForestClassifier()

    def fetch_data(self, symbol, period='1d', interval='1m'):
        try:
            data = yf.download(symbol, period=period, interval=interval)
            if data.empty:
                logging.warning("No data fetched.")
                return None
            return self.add_technical_indicators(data)
        except Exception as e:
            logging.error(f"Error fetching data: {e}")
            return None
    
    def add_technical_indicators(self, data):
        try:
            data['MACD'], data['Signal'], _ = talib.MACD(data['Close'])
            data['RSI'] = talib.RSI(data['Close'])
            data.dropna(inplace=True)
            return data
        except Exception as e:
            logging.error(f"Error adding indicators: {e}")
            return None
    
    def predict(self, symbol):
        data = self.fetch_data(symbol)
        if data is None:
            return None
        
        X = data[['MACD', 'Signal', 'RSI']].tail(1)
        prediction = self.model.predict(X)
        return 'Buy' if prediction == 1 else 'Sell'
    
    def execute_trade(self, symbol, action):
        logging.info(f"Executing {action} order for {symbol}")
        # Placeholder for API trade execution
        
    def run(self, symbol):
        while True:
            action = self.predict(symbol)
            if action:
                self.execute_trade(symbol, action)
            time.sleep(60)  # 1-minute interval

if __name__ == "__main__":
    fyers = None  # Placeholder for Fyers API instance
    bot = TradingBot(fyers)
    bot.run("^NSEI")
