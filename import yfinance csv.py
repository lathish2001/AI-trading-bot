import yfinance as yf

# Define ticker symbol
ticker_symbol = '^NSEI'

# Download historical data
nifty_data = yf.download(ticker_symbol, start='2007-09-17', end='2025-03-26')

# Save data to CSV
nifty_data.to_csv('nifty_50_data_from2007_09_17_to_2025_03_26.csv')

print("CSV file saved successfully!")
