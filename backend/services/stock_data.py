import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import requests
from sqlalchemy.orm import Session
from database.models import Stock, StockData, TechnicalIndicator
from database.database import SessionLocal
from config.settings import settings
import logging
import asyncio
import aiohttp
import time

logger = logging.getLogger(__name__)

class StockDataService:
    """Service for fetching and managing stock data."""
    
    def __init__(self):
        self.session = SessionLocal()
        self._price_cache = {}
    
    def __del__(self):
        if hasattr(self, 'session'):
            self.session.close()
    
    async def fetch_stock_data(self, symbol: str, period: str = "1y") -> Optional[pd.DataFrame]:
        """Fetch stock data from yFinance."""
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period)
            
            if data.empty:
                logger.warning(f"No data found for symbol: {symbol}")
                return None
            
            # Reset index to make Date a column
            data.reset_index(inplace=True)
            return data
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {str(e)}")
            return None
    
    async def fetch_real_time_price(self, symbol: str) -> Optional[Dict]:
        """Fetch real-time price data with 60s in-memory caching."""
        now = time.time()
        if symbol in self._price_cache and now - self._price_cache[symbol]['_cached_at'] < 60:
            return self._price_cache[symbol]['data']
            
        try:
            await asyncio.sleep(0.01)
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            data = {
                'symbol': symbol,
                'current_price': info.get('currentPrice', 0) or info.get('regularMarketPrice', 0),
                'previous_close': info.get('previousClose', 0),
                'open': info.get('open', 0),
                'day_high': info.get('dayHigh', 0),
                'day_low': info.get('dayLow', 0),
                'volume': info.get('volume', 0),
                'market_cap': info.get('marketCap', 0),
                'timestamp': datetime.now()
            }
            self._price_cache[symbol] = {'data': data, '_cached_at': now}
            return data
            
        except Exception as e:
            logger.error(f"Error fetching real-time data for {symbol}: {str(e)}")
            return None
    
    async def fetch_multiple_stocks(self, symbols: List[str]) -> Dict[str, pd.DataFrame]:
        """Fetch data for multiple stocks concurrently."""
        tasks = [self.fetch_stock_data(symbol) for symbol in symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        stock_data = {}
        for symbol, result in zip(symbols, results):
            if isinstance(result, pd.DataFrame) and not result.empty:
                stock_data[symbol] = result
            elif isinstance(result, Exception):
                logger.error(f"Error fetching {symbol}: {str(result)}")
        
        return stock_data
    
    def store_stock_data(self, symbol: str, data: pd.DataFrame):
        """Store stock data using efficient bulk insertions."""
        try:
            # Get or create stock
            stock = self.session.query(Stock).filter(Stock.symbol == symbol).first()
            if not stock:
                ticker = yf.Ticker(symbol)
                info = ticker.info
                stock = Stock(
                    symbol=symbol,
                    name=info.get('longName', symbol),
                    sector=info.get('sector'),
                    industry=info.get('industry'),
                    market_cap=info.get('marketCap')
                )
                self.session.add(stock)
                self.session.commit()
                self.session.refresh(stock)
            
            # Fetch existing dates to avoid N+1 queries
            import datetime as dt
            existing_dates = {
                row.timestamp.strftime('%Y-%m-%d') if isinstance(row.timestamp, dt.date) else row.timestamp
                for row in self.session.query(StockData.timestamp).filter(StockData.stock_id == stock.id).all()
            }
            
            new_records = []
            for _, row in data.iterrows():
                # ensure timestamp matches string format
                ts = row['Date'] if isinstance(row['Date'], pd.Timestamp) else pd.to_datetime(row['Date'])
                ts_str = ts.strftime('%Y-%m-%d')
                
                if ts_str not in existing_dates:
                    new_records.append(StockData(
                        stock_id=stock.id,
                        timestamp=row['Date'],
                        open_price=row['Open'],
                        high_price=row['High'],
                        low_price=row['Low'],
                        close_price=row['Close'],
                        volume=int(row['Volume']),
                        adjusted_close=row.get('Adj Close', row['Close'])
                    ))
                    existing_dates.add(ts_str) # prevent duplicates within the same batch
            
            if new_records:
                self.session.bulk_save_objects(new_records)
                self.session.commit()
                logger.info(f"Bulk stored {len(new_records)} records for {symbol}")
            
        except Exception as e:
            logger.error(f"Error storing data for {symbol}: {str(e)}")
            self.session.rollback()
    
    def get_stock_data(self, symbol: str, days: int = 365) -> Optional[pd.DataFrame]:
        """Get stock data from database."""
        try:
            stock = self.session.query(Stock).filter(Stock.symbol == symbol).first()
            if not stock:
                return None
            
            start_date = datetime.now() - timedelta(days=days)
            
            query = self.session.query(StockData).filter(
                StockData.stock_id == stock.id,
                StockData.timestamp >= start_date
            ).order_by(StockData.timestamp)
            
            data = pd.read_sql(query.statement, self.session.bind)
            return data
            
        except Exception as e:
            logger.error(f"Error retrieving data for {symbol}: {str(e)}")
            return None
    
    async def update_stock_list(self, symbols: List[str]):
        """Update stock list and fetch latest data."""
        for symbol in symbols:
            try:
                data = await self.fetch_stock_data(symbol, period="5d")  # Last 5 days
                if data is not None:
                    self.store_stock_data(symbol, data)
                    
                # Small delay to avoid rate limiting
                await asyncio.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Error updating {symbol}: {str(e)}")

class AlternativeDataService:
    """Service for fetching data from alternative sources."""
    
    def __init__(self):
        self.alpha_vantage_key = settings.ALPHA_VANTAGE_API_KEY
        self.finnhub_key = settings.FINNHUB_API_KEY
    
    async def fetch_from_alpha_vantage(self, symbol: str, function: str = "TIME_SERIES_DAILY"):
        """Fetch data from Alpha Vantage API."""
        if not self.alpha_vantage_key:
            logger.warning("Alpha Vantage API key not configured")
            return None
        
        url = "https://www.alphavantage.co/query"
        params = {
            'function': function,
            'symbol': symbol,
            'apikey': self.alpha_vantage_key,
            'outputsize': 'compact'
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as response:
                    data = await response.json()
                    
                    if 'Error Message' in data:
                        logger.error(f"Alpha Vantage error: {data['Error Message']}")
                        return None
                    
                    return data
                    
        except Exception as e:
            logger.error(f"Error fetching from Alpha Vantage: {str(e)}")
            return None
    
    async def fetch_from_finnhub(self, symbol: str, resolution: str = "D", count: int = 365):
        """Fetch data from Finnhub API."""
        if not self.finnhub_key:
            logger.warning("Finnhub API key not configured")
            return None
        
        url = "https://finnhub.io/api/v1/stock/candle"
        
        # Calculate timestamps
        end_time = int(datetime.now().timestamp())
        start_time = int((datetime.now() - timedelta(days=count)).timestamp())
        
        params = {
            'symbol': symbol,
            'resolution': resolution,
            'from': start_time,
            'to': end_time,
            'token': self.finnhub_key
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as response:
                    data = await response.json()
                    
                    if data.get('s') == 'no_data':
                        logger.warning(f"No data available for {symbol}")
                        return None
                    
                    return data
                    
        except Exception as e:
            logger.error(f"Error fetching from Finnhub: {str(e)}")
            return None

# Global instances
stock_data_service = StockDataService()
alternative_data_service = AlternativeDataService()
