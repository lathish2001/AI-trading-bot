import finnhub
from transformers import pipeline

# Initialize the Finnhub client with your API key
finnhub_client = finnhub.Client(api_key='ctl4gvpr01qn6d7k4b60ctl4gvpr01qn6d7k4b6g')

# Initialize the sentiment analysis pipeline
sentiment_analyzer = pipeline('sentiment-analysis')

def fetch_news_sentiment(symbols):
    news_data = {}

    for symbol in symbols:
        # Fetch the latest news for the given symbol
        news = finnhub_client.company_news(symbol, _from='2024-12-01', to='2024-12-24')
        news_details = []

        for article in news:
            headline = article['headline']
            # Perform sentiment analysis on the headline
            sentiment = sentiment_analyzer(headline)[0]
            sentiment_details = {
                'Headline': headline,
                'Sentiment': sentiment['label'],
                'Score': sentiment['score']
            }
            news_details.append(sentiment_details)

        news_data[symbol] = news_details

    return news_data

# List of company symbols to analyze
company_symbols = ['AAPL', 'GOOGL', 'AMZN', 'TSLA', 'MSFT', 'META']

# Fetch and display the news sentiment data
news_sentiment = fetch_news_sentiment(company_symbols)
for symbol, articles in news_sentiment.items():
    print(f"News Sentiment for {symbol}:")
    for article in articles:
        print(f"  Headline: {article['Headline']}")
        print(f"  Sentiment: {article['Sentiment']}")
        print(f"  Score: {article['Score']:.2f}")
        print()
