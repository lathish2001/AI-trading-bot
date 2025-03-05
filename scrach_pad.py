import logging
from venv import logger

import newsapi

import time
import datetime
import numpy as np
import pandas as pd
import yfinance as yf  # In case you need to download data in future
from sklearn.preprocessing import MinMaxScaler
import ta
import tensorflow as tf
from datetime import datetime as dt, timedelta
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import matplotlib.pyplot as plt
import optuna
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logging.basicConfig(level=logging.INFO)
analyzer = SentimentIntensityAnalyzer()
newsapi = NewsApiClient(api_key='c8bdf9a6c464442398881c97355d5a9e')
def get_news_sentiment():
    if newsapi is None:
        return 0.0
    try:
        news = newsapi.get_everything(q='NIFTY 50 OR NSE', 
                                     language='en', 
                                     sort_by='relevancy', 
                                     page_size=5)
        articles = news['articles']
        if not articles:
            return 0.0
        sentiment_score = 0
        for article in articles:
            sentiment_score += analyzer.polarity_scores(article['title'])['compound']

        print(sentiment_score)
        return sentiment_score / len(articles)
    except Exception as e:
        logger.error(f"❌ News API error: {e}")
        return 0.0

def get_news_sentiment():
    logging.info("Fetching news sentiment")
    if newsapi is None:
        logging.error("❌ NewsAPI is not initialized properly")
        return 0.0
    try:
        news = newsapi.get_everything(q='NIFTY 50 OR NSE', 
                                     language='en', 
                                     sort_by='relevancy', 
                                     page_size=5,
                                     timeout=10)
        logging.info("News fetched successfully")
        articles = news.get('articles', [])
        if not articles:
            logging.warning("No articles found")
            return 0.0
        sentiment_score = 0
        for article in articles:
            sentiment_score += analyzer.polarity_scores(article['title'])['compound']
        return sentiment_score / len(articles)
    except Exception as e:
        logging.error(f"❌ Error fetching news: {e}")
        return 0.0

get_news_sentiment()