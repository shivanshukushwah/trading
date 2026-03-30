import pandas as pd
import numpy as np
import pandas_ta as ta
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session
from database.models import Stock, StockData, TechnicalIndicator
from database.database import SessionLocal
import logging

logger = logging.getLogger(__name__)

class TechnicalIndicatorService:
    """Service for calculating technical indicators."""
    
    def __init__(self):
        self.session = SessionLocal()
    
    def __del__(self):
        if hasattr(self, 'session'):
            self.session.close()
    
    def calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        return ta.rsi(prices, length=period)
    
    def calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
        """Calculate MACD (Moving Average Convergence Divergence)."""
        macd_data = ta.macd(prices, fast=fast, slow=slow, signal=signal)
        return {
            'macd': macd_data[f'MACD_{fast}_{slow}_{signal}'],
            'macd_signal': macd_data[f'MACDs_{fast}_{slow}_{signal}'],
            'macd_histogram': macd_data[f'MACDh_{fast}_{slow}_{signal}']
        }
    
    def calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, std: float = 2) -> Dict[str, pd.Series]:
        """Calculate Bollinger Bands."""
        bb_data = ta.bbands(prices, length=period, std=std)
        return {
            'bb_upper': bb_data[f'BBU_{period}_{std}'],
            'bb_middle': bb_data[f'BBM_{period}_{std}'],
            'bb_lower': bb_data[f'BBL_{period}_{std}']
        }
    
    def calculate_ema(self, prices: pd.Series, period: int) -> pd.Series:
        """Calculate Exponential Moving Average."""
        return ta.ema(prices, length=period)
    
    def calculate_sma(self, prices: pd.Series, period: int) -> pd.Series:
        """Calculate Simple Moving Average."""
        return ta.sma(prices, length=period)
    
    def calculate_stochastic(self, high: pd.Series, low: pd.Series, close: pd.Series, 
                           k_period: int = 14, d_period: int = 3) -> Dict[str, pd.Series]:
        """Calculate Stochastic Oscillator."""
        stoch_data = ta.stoch(high, low, close, k=k_period, d=d_period)
        return {
            'stoch_k': stoch_data[f'STOCHk_{k_period}_{d_period}_{d_period}'],
            'stoch_d': stoch_data[f'STOCHd_{k_period}_{d_period}_{d_period}']
        }
    
    def calculate_atr(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        return ta.atr(high, low, close, length=period)
    
    def calculate_adx(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> Dict[str, pd.Series]:
        """Calculate Average Directional Index."""
        adx_data = ta.adx(high, low, close, length=period)
        return {
            'adx': adx_data[f'ADX_{period}'],
            'dmp': adx_data[f'DMP_{period}'],
            'dmn': adx_data[f'DMN_{period}']
        }
    
    def calculate_williams_r(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Williams %R."""
        return ta.willr(high, low, close, length=period)
    
    def calculate_cci(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
        """Calculate Commodity Channel Index."""
        return ta.cci(high, low, close, length=period)
    
    def calculate_all_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate all technical indicators for a dataset."""
        try:
            df = data.copy()
            
            # Price-based indicators
            df['rsi'] = self.calculate_rsi(df['close_price'])
            df['rsi_oversold'] = df['rsi'] < 30
            df['rsi_overbought'] = df['rsi'] > 70
            
            # MACD
            macd_data = self.calculate_macd(df['close_price'])
            df['macd'] = macd_data['macd']
            df['macd_signal'] = macd_data['macd_signal']
            df['macd_histogram'] = macd_data['macd_histogram']
            df['macd_bullish'] = df['macd'] > df['macd_signal']
            
            # Bollinger Bands
            bb_data = self.calculate_bollinger_bands(df['close_price'])
            df['bb_upper'] = bb_data['bb_upper']
            df['bb_middle'] = bb_data['bb_middle']
            df['bb_lower'] = bb_data['bb_lower']
            df['bb_squeeze'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle'] < 0.1
            
            # Moving Averages
            df['ema_12'] = self.calculate_ema(df['close_price'], 12)
            df['ema_26'] = self.calculate_ema(df['close_price'], 26)
            df['sma_20'] = self.calculate_sma(df['close_price'], 20)
            df['sma_50'] = self.calculate_sma(df['close_price'], 50)
            df['sma_200'] = self.calculate_sma(df['close_price'], 200)
            
            # Golden Cross and Death Cross
            df['golden_cross'] = (df['sma_50'] > df['sma_200']) & (df['sma_50'].shift(1) <= df['sma_200'].shift(1))
            df['death_cross'] = (df['sma_50'] < df['sma_200']) & (df['sma_50'].shift(1) >= df['sma_200'].shift(1))
            
            # Stochastic
            stoch_data = self.calculate_stochastic(df['high_price'], df['low_price'], df['close_price'])
            df['stoch_k'] = stoch_data['stoch_k']
            df['stoch_d'] = stoch_data['stoch_d']
            
            # ATR for volatility
            df['atr'] = self.calculate_atr(df['high_price'], df['low_price'], df['close_price'])
            
            # ADX for trend strength
            adx_data = self.calculate_adx(df['high_price'], df['low_price'], df['close_price'])
            df['adx'] = adx_data['adx']
            df['dmp'] = adx_data['dmp']
            df['dmn'] = adx_data['dmn']
            
            # Williams %R
            df['williams_r'] = self.calculate_williams_r(df['high_price'], df['low_price'], df['close_price'])
            
            # CCI
            df['cci'] = self.calculate_cci(df['high_price'], df['low_price'], df['close_price'])
            
            # Volume indicators
            df['volume_sma'] = self.calculate_sma(df['volume'], 20)
            df['volume_spike'] = df['volume'] > (df['volume_sma'] * 2)
            
            # Price momentum
            df['price_change'] = df['close_price'].pct_change()
            df['price_momentum_5'] = df['close_price'].pct_change(5)
            df['price_momentum_10'] = df['close_price'].pct_change(10)
            
            return df
            
        except Exception as e:
            logger.error(f"Error calculating indicators: {str(e)}")
            return data
    
    def store_technical_indicators(self, symbol: str, indicators_df: pd.DataFrame):
        """Store technical indicators in database using efficient bulk insertions."""
        try:
            stock = self.session.query(Stock).filter(Stock.symbol == symbol).first()
            if not stock:
                logger.error(f"Stock {symbol} not found")
                return
            
            import datetime as dt
            existing_dates = {
                row.timestamp.strftime('%Y-%m-%d') if isinstance(row.timestamp, dt.date) else row.timestamp
                for row in self.session.query(TechnicalIndicator.timestamp).filter(TechnicalIndicator.stock_id == stock.id).all()
            }
            
            new_records = []
            for _, row in indicators_df.iterrows():
                if pd.isna(row.get('timestamp')):
                    continue
                
                ts = row['timestamp'] if isinstance(row['timestamp'], pd.Timestamp) else pd.to_datetime(row['timestamp'])
                ts_str = ts.strftime('%Y-%m-%d')
                
                if ts_str not in existing_dates:
                    new_records.append(TechnicalIndicator(
                        stock_id=stock.id,
                        timestamp=row['timestamp'],
                        rsi=row.get('rsi'),
                        macd=row.get('macd'),
                        macd_signal=row.get('macd_signal'),
                        macd_histogram=row.get('macd_histogram'),
                        ema_12=row.get('ema_12'),
                        ema_26=row.get('ema_26'),
                        bb_upper=row.get('bb_upper'),
                        bb_middle=row.get('bb_middle'),
                        bb_lower=row.get('bb_lower'),
                        sma_20=row.get('sma_20'),
                        sma_50=row.get('sma_50')
                    ))
                    existing_dates.add(ts_str)
            
            if new_records:
                self.session.bulk_save_objects(new_records)
                self.session.commit()
                logger.info(f"Bulk stored {len(new_records)} technical indicators for {symbol}")
            
        except Exception as e:
            logger.error(f"Error storing indicators for {symbol}: {str(e)}")
            self.session.rollback()
    
    def get_latest_indicators(self, symbol: str, limit: int = 100) -> Optional[pd.DataFrame]:
        """Get latest technical indicators for a symbol."""
        try:
            stock = self.session.query(Stock).filter(Stock.symbol == symbol).first()
            if not stock:
                return None
            
            query = self.session.query(TechnicalIndicator).filter(
                TechnicalIndicator.stock_id == stock.id
            ).order_by(TechnicalIndicator.timestamp.desc()).limit(limit)
            
            return pd.read_sql(query.statement, self.session.bind)
            
        except Exception as e:
            logger.error(f"Error retrieving indicators for {symbol}: {str(e)}")
            return None
    
    def generate_trading_signals(self, indicators_df: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals based on technical indicators."""
        df = indicators_df.copy()
        
        # Initialize signals
        df['signal'] = 0  # 0: Hold, 1: Buy, -1: Sell
        df['signal_strength'] = 0.0  # 0-1 confidence
        df['signal_reasons'] = ''
        
        signals = []
        reasons = []
        strengths = []
        
        for i in range(len(df)):
            signal = 0
            strength = 0.0
            reason_list = []
            
            # RSI signals
            if not pd.isna(df.iloc[i]['rsi']):
                if df.iloc[i]['rsi'] < 30:
                    signal += 1
                    strength += 0.2
                    reason_list.append("RSI oversold")
                elif df.iloc[i]['rsi'] > 70:
                    signal -= 1
                    strength += 0.2
                    reason_list.append("RSI overbought")
            
            # MACD signals
            if not pd.isna(df.iloc[i]['macd']) and not pd.isna(df.iloc[i]['macd_signal']):
                if df.iloc[i]['macd'] > df.iloc[i]['macd_signal']:
                    signal += 1
                    strength += 0.15
                    reason_list.append("MACD bullish")
                else:
                    signal -= 1
                    strength += 0.15
                    reason_list.append("MACD bearish")
            
            # Bollinger Bands signals
            if not pd.isna(df.iloc[i]['bb_lower']) and not pd.isna(df.iloc[i]['bb_upper']):
                if df.iloc[i]['close_price'] < df.iloc[i]['bb_lower']:
                    signal += 1
                    strength += 0.15
                    reason_list.append("Below BB lower")
                elif df.iloc[i]['close_price'] > df.iloc[i]['bb_upper']:
                    signal -= 1
                    strength += 0.15
                    reason_list.append("Above BB upper")
            
            # Moving Average signals
            if not pd.isna(df.iloc[i]['sma_20']) and not pd.isna(df.iloc[i]['sma_50']):
                if df.iloc[i]['close_price'] > df.iloc[i]['sma_20'] > df.iloc[i]['sma_50']:
                    signal += 1
                    strength += 0.1
                    reason_list.append("Above MAs")
                elif df.iloc[i]['close_price'] < df.iloc[i]['sma_20'] < df.iloc[i]['sma_50']:
                    signal -= 1
                    strength += 0.1
                    reason_list.append("Below MAs")
            
            # Normalize signal
            if signal > 0:
                final_signal = 1
            elif signal < 0:
                final_signal = -1
            else:
                final_signal = 0
            
            signals.append(final_signal)
            strengths.append(min(strength, 1.0))
            reasons.append(", ".join(reason_list))
        
        df['signal'] = signals
        df['signal_strength'] = strengths
        df['signal_reasons'] = reasons
        
        return df

# Global instance
technical_indicator_service = TechnicalIndicatorService()
