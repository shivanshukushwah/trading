import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from sqlalchemy.orm import Session
from database.models import Stock, CandlestickPattern
from database.database import SessionLocal
import logging

logger = logging.getLogger(__name__)

class PatternRecognitionService:
    """Service for recognizing candlestick patterns."""
    
    def __init__(self):
        self.session = SessionLocal()
    
    def __del__(self):
        if hasattr(self, 'session'):
            self.session.close()
    
    def is_doji(self, open_price: float, close_price: float, high_price: float, low_price: float, threshold: float = 0.1) -> bool:
        """Detect Doji pattern."""
        body_size = abs(close_price - open_price)
        total_range = high_price - low_price
        
        if total_range == 0:
            return False
        
        return (body_size / total_range) < threshold
    
    def is_hammer(self, open_price: float, close_price: float, high_price: float, low_price: float) -> bool:
        """Detect Hammer pattern."""
        body_size = abs(close_price - open_price)
        lower_shadow = min(open_price, close_price) - low_price
        upper_shadow = high_price - max(open_price, close_price)
        
        # Hammer criteria: small body, long lower shadow, small upper shadow
        return (
            lower_shadow > 2 * body_size and
            upper_shadow < body_size and
            body_size > 0
        )
    
    def is_hanging_man(self, open_price: float, close_price: float, high_price: float, low_price: float) -> bool:
        """Detect Hanging Man pattern (same as hammer but in uptrend)."""
        return self.is_hammer(open_price, close_price, high_price, low_price)
    
    def is_shooting_star(self, open_price: float, close_price: float, high_price: float, low_price: float) -> bool:
        """Detect Shooting Star pattern."""
        body_size = abs(close_price - open_price)
        lower_shadow = min(open_price, close_price) - low_price
        upper_shadow = high_price - max(open_price, close_price)
        
        # Shooting star criteria: small body, long upper shadow, small lower shadow
        return (
            upper_shadow > 2 * body_size and
            lower_shadow < body_size and
            body_size > 0
        )
    
    def is_engulfing_bullish(self, prev_open: float, prev_close: float, curr_open: float, curr_close: float) -> bool:
        """Detect Bullish Engulfing pattern."""
        # Previous candle is bearish, current is bullish
        prev_bearish = prev_close < prev_open
        curr_bullish = curr_close > curr_open
        
        # Current candle engulfs previous
        engulfs = curr_open < prev_close and curr_close > prev_open
        
        return prev_bearish and curr_bullish and engulfs
    
    def is_engulfing_bearish(self, prev_open: float, prev_close: float, curr_open: float, curr_close: float) -> bool:
        """Detect Bearish Engulfing pattern."""
        # Previous candle is bullish, current is bearish
        prev_bullish = prev_close > prev_open
        curr_bearish = curr_close < curr_open
        
        # Current candle engulfs previous
        engulfs = curr_open > prev_close and curr_close < prev_open
        
        return prev_bullish and curr_bearish and engulfs
    
    def is_morning_star(self, data: pd.DataFrame, index: int) -> bool:
        """Detect Morning Star pattern (3-candle pattern)."""
        if index < 2:
            return False
        
        # First candle: bearish
        first = data.iloc[index - 2]
        first_bearish = first['close_price'] < first['open_price']
        
        # Second candle: small body (doji or small candle)
        second = data.iloc[index - 1]
        second_small = abs(second['close_price'] - second['open_price']) < abs(first['close_price'] - first['open_price']) * 0.3
        
        # Third candle: bullish
        third = data.iloc[index]
        third_bullish = third['close_price'] > third['open_price']
        
        # Gap conditions
        gap_down = second['high_price'] < first['close_price']
        gap_up = third['open_price'] > second['high_price']
        
        return first_bearish and second_small and third_bullish and gap_down and gap_up
    
    def is_evening_star(self, data: pd.DataFrame, index: int) -> bool:
        """Detect Evening Star pattern (3-candle pattern)."""
        if index < 2:
            return False
        
        # First candle: bullish
        first = data.iloc[index - 2]
        first_bullish = first['close_price'] > first['open_price']
        
        # Second candle: small body (doji or small candle)
        second = data.iloc[index - 1]
        second_small = abs(second['close_price'] - second['open_price']) < abs(first['close_price'] - first['open_price']) * 0.3
        
        # Third candle: bearish
        third = data.iloc[index]
        third_bearish = third['close_price'] < third['open_price']
        
        # Gap conditions
        gap_up = second['low_price'] > first['close_price']
        gap_down = third['open_price'] < second['low_price']
        
        return first_bullish and second_small and third_bearish and gap_up and gap_down
    
    def is_piercing_pattern(self, prev_open: float, prev_close: float, prev_high: float, prev_low: float,
                           curr_open: float, curr_close: float, curr_high: float, curr_low: float) -> bool:
        """Detect Piercing Pattern."""
        # Previous candle is bearish
        prev_bearish = prev_close < prev_open
        
        # Current candle is bullish
        curr_bullish = curr_close > curr_open
        
        # Current opens below previous low and closes above midpoint
        opens_below = curr_open < prev_low
        closes_above_mid = curr_close > (prev_open + prev_close) / 2
        
        return prev_bearish and curr_bullish and opens_below and closes_above_mid
    
    def is_dark_cloud_cover(self, prev_open: float, prev_close: float, prev_high: float, prev_low: float,
                           curr_open: float, curr_close: float, curr_high: float, curr_low: float) -> bool:
        """Detect Dark Cloud Cover pattern."""
        # Previous candle is bullish
        prev_bullish = prev_close > prev_open
        
        # Current candle is bearish
        curr_bearish = curr_close < curr_open
        
        # Current opens above previous high and closes below midpoint
        opens_above = curr_open > prev_high
        closes_below_mid = curr_close < (prev_open + prev_close) / 2
        
        return prev_bullish and curr_bearish and opens_above and closes_below_mid
    
    def detect_patterns(self, data: pd.DataFrame) -> List[Dict]:
        """Detect all candlestick patterns in the data."""
        patterns = []
        
        for i in range(len(data)):
            row = data.iloc[i]
            timestamp = row['timestamp']
            open_price = row['open_price']
            close_price = row['close_price']
            high_price = row['high_price']
            low_price = row['low_price']
            
            # Single candle patterns
            if self.is_doji(open_price, close_price, high_price, low_price):
                patterns.append({
                    'timestamp': timestamp,
                    'pattern_name': 'Doji',
                    'pattern_type': 'neutral',
                    'confidence': 0.7
                })
            
            if self.is_hammer(open_price, close_price, high_price, low_price):
                patterns.append({
                    'timestamp': timestamp,
                    'pattern_name': 'Hammer',
                    'pattern_type': 'bullish',
                    'confidence': 0.8
                })
            
            if self.is_shooting_star(open_price, close_price, high_price, low_price):
                patterns.append({
                    'timestamp': timestamp,
                    'pattern_name': 'Shooting Star',
                    'pattern_type': 'bearish',
                    'confidence': 0.8
                })
            
            # Two candle patterns
            if i > 0:
                prev_row = data.iloc[i - 1]
                
                if self.is_engulfing_bullish(
                    prev_row['open_price'], prev_row['close_price'],
                    open_price, close_price
                ):
                    patterns.append({
                        'timestamp': timestamp,
                        'pattern_name': 'Bullish Engulfing',
                        'pattern_type': 'bullish',
                        'confidence': 0.85
                    })
                
                if self.is_engulfing_bearish(
                    prev_row['open_price'], prev_row['close_price'],
                    open_price, close_price
                ):
                    patterns.append({
                        'timestamp': timestamp,
                        'pattern_name': 'Bearish Engulfing',
                        'pattern_type': 'bearish',
                        'confidence': 0.85
                    })
                
                if self.is_piercing_pattern(
                    prev_row['open_price'], prev_row['close_price'], prev_row['high_price'], prev_row['low_price'],
                    open_price, close_price, high_price, low_price
                ):
                    patterns.append({
                        'timestamp': timestamp,
                        'pattern_name': 'Piercing Pattern',
                        'pattern_type': 'bullish',
                        'confidence': 0.75
                    })
                
                if self.is_dark_cloud_cover(
                    prev_row['open_price'], prev_row['close_price'], prev_row['high_price'], prev_row['low_price'],
                    open_price, close_price, high_price, low_price
                ):
                    patterns.append({
                        'timestamp': timestamp,
                        'pattern_name': 'Dark Cloud Cover',
                        'pattern_type': 'bearish',
                        'confidence': 0.75
                    })
            
            # Three candle patterns
            if self.is_morning_star(data, i):
                patterns.append({
                    'timestamp': timestamp,
                    'pattern_name': 'Morning Star',
                    'pattern_type': 'bullish',
                    'confidence': 0.9
                })
            
            if self.is_evening_star(data, i):
                patterns.append({
                    'timestamp': timestamp,
                    'pattern_name': 'Evening Star',
                    'pattern_type': 'bearish',
                    'confidence': 0.9
                })
        
        return patterns
    
    def store_patterns(self, symbol: str, patterns: List[Dict]):
        """Store detected patterns in database."""
        try:
            stock = self.session.query(Stock).filter(Stock.symbol == symbol).first()
            if not stock:
                logger.error(f"Stock {symbol} not found")
                return
            
            for pattern_data in patterns:
                pattern = CandlestickPattern(
                    stock_id=stock.id,
                    timestamp=pattern_data['timestamp'],
                    pattern_name=pattern_data['pattern_name'],
                    pattern_type=pattern_data['pattern_type'],
                    confidence=pattern_data['confidence']
                )
                
                # Check if pattern already exists
                existing = self.session.query(CandlestickPattern).filter(
                    CandlestickPattern.stock_id == stock.id,
                    CandlestickPattern.timestamp == pattern_data['timestamp'],
                    CandlestickPattern.pattern_name == pattern_data['pattern_name']
                ).first()
                
                if not existing:
                    self.session.add(pattern)
            
            self.session.commit()
            logger.info(f"Stored {len(patterns)} patterns for {symbol}")
            
        except Exception as e:
            logger.error(f"Error storing patterns for {symbol}: {str(e)}")
            self.session.rollback()
    
    def get_recent_patterns(self, symbol: str, days: int = 30) -> List[Dict]:
        """Get recent patterns for a symbol."""
        try:
            stock = self.session.query(Stock).filter(Stock.symbol == symbol).first()
            if not stock:
                return []
            
            from datetime import datetime, timedelta
            start_date = datetime.now() - timedelta(days=days)
            
            patterns = self.session.query(CandlestickPattern).filter(
                CandlestickPattern.stock_id == stock.id,
                CandlestickPattern.timestamp >= start_date
            ).order_by(CandlestickPattern.timestamp.desc()).all()
            
            return [
                {
                    'timestamp': p.timestamp,
                    'pattern_name': p.pattern_name,
                    'pattern_type': p.pattern_type,
                    'confidence': p.confidence
                }
                for p in patterns
            ]
            
        except Exception as e:
            logger.error(f"Error retrieving patterns for {symbol}: {str(e)}")
            return []

# Global instance
pattern_recognition_service = PatternRecognitionService()
