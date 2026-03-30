import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sqlalchemy.orm import Session
from database.models import NewsSentiment, Stock
from database.database import SessionLocal
import os
from datetime import datetime

NEWS_API_KEY = os.getenv("NEWS_API_KEY")
NEWS_API_URL = "https://newsapi.org/v2/everything"

def fetch_news(symbol: str, max_articles: int = 10):
    params = {
        "q": symbol,
        "apiKey": NEWS_API_KEY,
        "pageSize": max_articles,
        "sortBy": "publishedAt"
    }
    try:
        response = requests.get(NEWS_API_URL, params=params)
        response.raise_for_status()
        return response.json().get("articles", [])
    except Exception as e:
        print(f"Error fetching news: {e}")
        return []

def analyze_sentiment(text: str):
    analyzer = SentimentIntensityAnalyzer()
    score = analyzer.polarity_scores(text)
    compound = score["compound"]
    if compound > 0.05:
        label = "POSITIVE"
    elif compound < -0.05:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"
    return compound, label

def store_news_sentiment(symbol: str, article: dict, sentiment_score: float, sentiment_label: str, session: Session):
    stock = session.query(Stock).filter(Stock.symbol == symbol).first()
    if not stock:
        print(f"Stock {symbol} not found in DB.")
        return
    news_sentiment = NewsSentiment(
        stock_id=stock.id,
        news_title=article.get("title", ""),
        news_url=article.get("url", ""),
        published_at=datetime.strptime(article.get("publishedAt", ""), "%Y-%m-%dT%H:%M:%SZ") if article.get("publishedAt") else None,
        sentiment_score=sentiment_score,
        sentiment_label=sentiment_label,
        created_at=datetime.now()
    )
    session.add(news_sentiment)
    session.commit()

def news_sentiment_pipeline(symbol: str):
    session = SessionLocal()
    articles = fetch_news(symbol)
    for article in articles:
        text = article.get("title", "") + " " + article.get("description", "")
        score, label = analyze_sentiment(text)
        store_news_sentiment(symbol, article, score, label, session)
    session.close()
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import requests
import feedparser
from bs4 import BeautifulSoup
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import re
from datetime import datetime, timedelta
import logging
from sqlalchemy.orm import Session
from database.models import NewsArticle, Stock
from database.database import SessionLocal
from config.settings import settings
import asyncio
import aiohttp

logger = logging.getLogger(__name__)

class NewsSentimentService:
    """Service for fetching news and analyzing sentiment."""
    
    def __init__(self):
        self.session = SessionLocal()
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.finbert_analyzer = None
        self.news_sources = {
            'newsapi': 'https://newsapi.org/v2/everything',
            'alpha_vantage_news': 'https://www.alphavantage.co/query',
            'finnhub_news': 'https://finnhub.io/api/v1/company-news'
        }
        self.rss_feeds = [
            'https://feeds.finance.yahoo.com/rss/2.0/headline',
            'https://www.marketwatch.com/rss/topstories',
            'https://feeds.bloomberg.com/markets/news.rss',
            'https://www.cnbc.com/id/100003114/device/rss/rss.html'
        ]
        
        # Initialize FinBERT
        self._initialize_finbert()
    
    def __del__(self):
        if hasattr(self, 'session'):
            self.session.close()
    
    def _initialize_finbert(self):
        """Initialize FinBERT model for financial sentiment analysis."""
        try:
            model_name = "ProsusAI/finbert"
            self.finbert_analyzer = pipeline(
                "sentiment-analysis",
                model=model_name,
                tokenizer=model_name,
                return_all_scores=True
            )
            logger.info("FinBERT model initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing FinBERT: {str(e)}")
            self.finbert_analyzer = None
    
    async def fetch_news_from_api(self, symbol: str, days: int = 7) -> List[Dict[str, Any]]:
        """Fetch news from various APIs."""
        news_articles = []
        
        # NewsAPI
        if settings.NEWS_API_KEY:
            try:
                newsapi_articles = await self._fetch_from_newsapi(symbol, days)
                news_articles.extend(newsapi_articles)
            except Exception as e:
                logger.error(f"Error fetching from NewsAPI: {str(e)}")
        
        # Alpha Vantage News
        if settings.ALPHA_VANTAGE_API_KEY:
            try:
                av_articles = await self._fetch_from_alpha_vantage_news(symbol)
                news_articles.extend(av_articles)
            except Exception as e:
                logger.error(f"Error fetching from Alpha Vantage: {str(e)}")
        
        # Finnhub News
        if settings.FINNHUB_API_KEY:
            try:
                finnhub_articles = await self._fetch_from_finnhub_news(symbol, days)
                news_articles.extend(finnhub_articles)
            except Exception as e:
                logger.error(f"Error fetching from Finnhub: {str(e)}")
        
        return news_articles
    
    async def _fetch_from_newsapi(self, symbol: str, days: int) -> List[Dict[str, Any]]:
        """Fetch news from NewsAPI."""
        articles = []
        
        # Calculate date range
        to_date = datetime.now()
        from_date = to_date - timedelta(days=days)
        
        params = {
            'q': f'{symbol} OR stock OR shares',
            'from': from_date.strftime('%Y-%m-%d'),
            'to': to_date.strftime('%Y-%m-%d'),
            'sortBy': 'publishedAt',
            'apiKey': settings.NEWS_API_KEY,
            'language': 'en',
            'pageSize': 50
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(self.news_sources['newsapi'], params=params) as response:
                    data = await response.json()
                    
                    if data.get('status') == 'ok':
                        for article in data.get('articles', []):
                            if article.get('title') and article.get('description'):
                                articles.append({
                                    'title': article['title'],
                                    'content': article.get('description', ''),
                                    'url': article.get('url'),
                                    'source': article.get('source', {}).get('name', 'NewsAPI'),
                                    'published_at': self._parse_date(article.get('publishedAt')),
                                    'symbols_mentioned': [symbol]
                                })
        except Exception as e:
            logger.error(f"Error fetching from NewsAPI: {str(e)}")
        
        return articles
    
    async def _fetch_from_alpha_vantage_news(self, symbol: str) -> List[Dict[str, Any]]:
        """Fetch news from Alpha Vantage."""
        articles = []
        
        params = {
            'function': 'NEWS_SENTIMENT',
            'tickers': symbol,
            'apikey': settings.ALPHA_VANTAGE_API_KEY,
            'limit': 50
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(self.news_sources['alpha_vantage_news'], params=params) as response:
                    data = await response.json()
                    
                    if 'feed' in data:
                        for article in data['feed']:
                            articles.append({
                                'title': article.get('title', ''),
                                'content': article.get('summary', ''),
                                'url': article.get('url'),
                                'source': article.get('source', 'Alpha Vantage'),
                                'published_at': self._parse_date(article.get('time_published')),
                                'symbols_mentioned': [symbol]
                            })
        except Exception as e:
            logger.error(f"Error fetching from Alpha Vantage: {str(e)}")
        
        return articles
    
    async def _fetch_from_finnhub_news(self, symbol: str, days: int) -> List[Dict[str, Any]]:
        """Fetch news from Finnhub."""
        articles = []
        
        # Calculate date range
        to_date = datetime.now()
        from_date = to_date - timedelta(days=days)
        
        params = {
            'symbol': symbol,
            'from': from_date.strftime('%Y-%m-%d'),
            'to': to_date.strftime('%Y-%m-%d'),
            'token': settings.FINNHUB_API_KEY
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(self.news_sources['finnhub_news'], params=params) as response:
                    data = await response.json()
                    
                    if isinstance(data, list):
                        for article in data:
                            articles.append({
                                'title': article.get('headline', ''),
                                'content': article.get('summary', ''),
                                'url': article.get('url'),
                                'source': article.get('source', 'Finnhub'),
                                'published_at': datetime.fromtimestamp(article.get('datetime', 0)),
                                'symbols_mentioned': [symbol]
                            })
        except Exception as e:
            logger.error(f"Error fetching from Finnhub: {str(e)}")
        
        return articles
    
    async def fetch_rss_news(self) -> List[Dict[str, Any]]:
        """Fetch news from RSS feeds."""
        articles = []
        
        for feed_url in self.rss_feeds:
            try:
                feed = feedparser.parse(feed_url)
                
                for entry in feed.entries[:20]:  # Limit to 20 articles per feed
                    # Extract symbols mentioned in title/summary
                    text = f"{entry.get('title', '')} {entry.get('summary', '')}"
                    symbols = self._extract_stock_symbols(text)
                    
                    articles.append({
                        'title': entry.get('title', ''),
                        'content': entry.get('summary', ''),
                        'url': entry.get('link'),
                        'source': feed.feed.get('title', 'RSS Feed'),
                        'published_at': self._parse_date(entry.get('published')),
                        'symbols_mentioned': symbols
                    })
                    
            except Exception as e:
                logger.error(f"Error fetching RSS feed {feed_url}: {str(e)}")
        
        return articles
    
    def _extract_stock_symbols(self, text: str) -> List[str]:
        """Extract stock symbols from text."""
        # Simple regex to find potential stock symbols
        symbols = re.findall(r'\b[A-Z]{1,5}\b', text)
        
        # Filter to known symbols (you could enhance this with a symbol database)
        known_symbols = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX']
        return [symbol for symbol in symbols if symbol in known_symbols]
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse date string to datetime object."""
        if not date_str:
            return None
        
        try:
            # Try different date formats
            formats = [
                '%Y-%m-%dT%H:%M:%SZ',
                '%Y-%m-%dT%H:%M:%S',
                '%a, %d %b %Y %H:%M:%S %Z',
                '%Y%m%dT%H%M%S'
            ]
            
            for fmt in formats:
                try:
                    return datetime.strptime(date_str, fmt)
                except ValueError:
                    continue
            
            # If all formats fail, return current time
            return datetime.now()
            
        except Exception as e:
            logger.error(f"Error parsing date {date_str}: {str(e)}")
            return datetime.now()
    
    def analyze_sentiment_vader(self, text: str) -> Dict[str, float]:
        """Analyze sentiment using VADER."""
        try:
            scores = self.vader_analyzer.polarity_scores(text)
            
            # Determine label based on compound score
            compound = scores['compound']
            if compound >= 0.05:
                label = 'POSITIVE'
            elif compound <= -0.05:
                label = 'NEGATIVE'
            else:
                label = 'NEUTRAL'
            
            return {
                'score': compound,
                'label': label,
                'positive': scores['pos'],
                'negative': scores['neg'],
                'neutral': scores['neu']
            }
            
        except Exception as e:
            logger.error(f"Error in VADER sentiment analysis: {str(e)}")
            return {'score': 0.0, 'label': 'NEUTRAL', 'positive': 0.0, 'negative': 0.0, 'neutral': 1.0}
    
    def analyze_sentiment_finbert(self, text: str) -> Dict[str, float]:
        """Analyze sentiment using FinBERT."""
        try:
            if not self.finbert_analyzer:
                return self.analyze_sentiment_vader(text)  # Fallback to VADER
            
            # Truncate text if too long
            max_length = 512
            if len(text) > max_length:
                text = text[:max_length]
            
            results = self.finbert_analyzer(text)
            
            # Convert to our format
            sentiment_map = {'positive': 'POSITIVE', 'negative': 'NEGATIVE', 'neutral': 'NEUTRAL'}
            
            best_result = max(results[0], key=lambda x: x['score'])
            label = sentiment_map.get(best_result['label'].lower(), 'NEUTRAL')
            
            # Convert score to -1 to 1 range
            if label == 'POSITIVE':
                score = best_result['score']
            elif label == 'NEGATIVE':
                score = -best_result['score']
            else:
                score = 0.0
            
            return {
                'score': score,
                'label': label,
                'confidence': best_result['score']
            }
            
        except Exception as e:
            logger.error(f"Error in FinBERT sentiment analysis: {str(e)}")
            return self.analyze_sentiment_vader(text)  # Fallback to VADER
    
    def analyze_sentiment_comprehensive(self, text: str) -> Dict[str, Any]:
        """Comprehensive sentiment analysis using multiple methods."""
        try:
            # VADER analysis
            vader_result = self.analyze_sentiment_vader(text)
            
            # FinBERT analysis
            finbert_result = self.analyze_sentiment_finbert(text)
            
            # Combine results (weighted average)
            vader_weight = 0.4
            finbert_weight = 0.6
            
            combined_score = (vader_result['score'] * vader_weight + 
                            finbert_result['score'] * finbert_weight)
            
            # Determine final label
            if combined_score >= 0.1:
                final_label = 'POSITIVE'
            elif combined_score <= -0.1:
                final_label = 'NEGATIVE'
            else:
                final_label = 'NEUTRAL'
            
            return {
                'combined_score': combined_score,
                'combined_label': final_label,
                'vader': vader_result,
                'finbert': finbert_result
            }
            
        except Exception as e:
            logger.error(f"Error in comprehensive sentiment analysis: {str(e)}")
            return {
                'combined_score': 0.0,
                'combined_label': 'NEUTRAL',
                'vader': {'score': 0.0, 'label': 'NEUTRAL'},
                'finbert': {'score': 0.0, 'label': 'NEUTRAL'}
            }
    
    def store_news_article(self, article_data: Dict[str, Any], sentiment_data: Dict[str, Any]):
        """Store news article with sentiment analysis in database."""
        try:
            article = NewsArticle(
                title=article_data['title'],
                content=article_data.get('content', ''),
                url=article_data.get('url'),
                source=article_data.get('source'),
                published_at=article_data.get('published_at'),
                sentiment_score=sentiment_data.get('combined_score', 0.0),
                sentiment_label=sentiment_data.get('combined_label', 'NEUTRAL'),
                symbols_mentioned=article_data.get('symbols_mentioned', [])
            )
            
            self.session.add(article)
            self.session.commit()
            
        except Exception as e:
            logger.error(f"Error storing news article: {str(e)}")
            self.session.rollback()
    
    async def process_news_for_symbol(self, symbol: str, days: int = 7) -> Dict[str, Any]:
        """Process news for a specific symbol."""
        try:
            # Fetch news from APIs
            api_articles = await self.fetch_news_from_api(symbol, days)
            
            # Fetch RSS news and filter for symbol
            rss_articles = await self.fetch_rss_news()
            symbol_rss_articles = [
                article for article in rss_articles 
                if symbol in article.get('symbols_mentioned', [])
            ]
            
            # Combine all articles
            all_articles = api_articles + symbol_rss_articles
            
            # Remove duplicates based on title
            unique_articles = []
            seen_titles = set()
            
            for article in all_articles:
                title = article.get('title', '').lower()
                if title not in seen_titles:
                    seen_titles.add(title)
                    unique_articles.append(article)
            
            # Analyze sentiment for each article
            processed_articles = []
            sentiment_scores = []
            
            for article in unique_articles:
                text = f"{article.get('title', '')} {article.get('content', '')}"
                sentiment = self.analyze_sentiment_comprehensive(text)
                
                # Store in database
                self.store_news_article(article, sentiment)
                
                processed_articles.append({
                    'article': article,
                    'sentiment': sentiment
                })
                
                sentiment_scores.append(sentiment['combined_score'])
            
            # Calculate overall sentiment
            if sentiment_scores:
                avg_sentiment = np.mean(sentiment_scores)
                sentiment_std = np.std(sentiment_scores)
                
                positive_count = sum(1 for score in sentiment_scores if score > 0.1)
                negative_count = sum(1 for score in sentiment_scores if score < -0.1)
                neutral_count = len(sentiment_scores) - positive_count - negative_count
            else:
                avg_sentiment = 0.0
                sentiment_std = 0.0
                positive_count = negative_count = neutral_count = 0
            
            return {
                'symbol': symbol,
                'total_articles': len(processed_articles),
                'avg_sentiment': avg_sentiment,
                'sentiment_std': sentiment_std,
                'sentiment_distribution': {
                    'positive': positive_count,
                    'negative': negative_count,
                    'neutral': neutral_count
                },
                'articles': processed_articles[:10]  # Return top 10 articles
            }
            
        except Exception as e:
            logger.error(f"Error processing news for {symbol}: {str(e)}")
            return {'symbol': symbol, 'error': str(e)}
    
    def get_recent_news_sentiment(self, symbol: str, days: int = 7) -> Dict[str, Any]:
        """Get recent news sentiment from database."""
        try:
            # Calculate date range
            start_date = datetime.now() - timedelta(days=days)
            
            articles = self.session.query(NewsArticle).filter(
                NewsArticle.published_at >= start_date,
                NewsArticle.symbols_mentioned.contains([symbol])
            ).order_by(NewsArticle.published_at.desc()).all()
            
            if not articles:
                return {'symbol': symbol, 'total_articles': 0, 'avg_sentiment': 0.0}
            
            sentiment_scores = [article.sentiment_score for article in articles if article.sentiment_score]
            
            if sentiment_scores:
                avg_sentiment = np.mean(sentiment_scores)
                sentiment_std = np.std(sentiment_scores)
                
                positive_count = sum(1 for score in sentiment_scores if score > 0.1)
                negative_count = sum(1 for score in sentiment_scores if score < -0.1)
                neutral_count = len(sentiment_scores) - positive_count - negative_count
            else:
                avg_sentiment = 0.0
                sentiment_std = 0.0
                positive_count = negative_count = neutral_count = 0
            
            recent_articles = []
            for article in articles[:10]:
                recent_articles.append({
                    'title': article.title,
                    'source': article.source,
                    'published_at': article.published_at,
                    'sentiment_score': article.sentiment_score,
                    'sentiment_label': article.sentiment_label,
                    'url': article.url
                })
            
            return {
                'symbol': symbol,
                'total_articles': len(articles),
                'avg_sentiment': avg_sentiment,
                'sentiment_std': sentiment_std,
                'sentiment_distribution': {
                    'positive': positive_count,
                    'negative': negative_count,
                    'neutral': neutral_count
                },
                'recent_articles': recent_articles
            }
            
        except Exception as e:
            logger.error(f"Error getting recent news sentiment: {str(e)}")
            return {'symbol': symbol, 'error': str(e)}

# Global instance
news_sentiment_service = NewsSentimentService()
