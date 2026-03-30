import pandas as pd
from database.database import SessionLocal
from database.models import BacktestResult, Stock
from datetime import datetime

def run_backtest(symbols, strategy, start_date, end_date, initial_cash=100000.0):
    session = SessionLocal()
    results = {}
    for symbol in symbols:
        # Fetch historical data (replace with your actual fetch logic)
        stock = session.query(Stock).filter(Stock.symbol == symbol).first()
        if not stock:
            continue
        # Dummy data for example
        dates = pd.date_range(start=start_date, end=end_date)
        prices = pd.Series(100 + (pd.np.random.randn(len(dates)).cumsum()), index=dates)
        # Simple SMA crossover strategy
        sma_short = prices.rolling(window=10).mean()
        sma_long = prices.rolling(window=30).mean()
        signals = (sma_short > sma_long).astype(int)
        positions = signals.shift(1).fillna(0)
        returns = prices.pct_change().fillna(0)
        pnl = (positions * returns).cumsum() * initial_cash
        equity_curve = (initial_cash + pnl).tolist()
        trades = positions.diff().abs().sum()
        win_rate = (pnl > 0).mean()
        total_return = pnl.iloc[-1]
        sharpe_ratio = returns.mean() / returns.std() * (252 ** 0.5)
        max_drawdown = (equity_curve - pd.Series(equity_curve).cummax()).min()
        # Store in DB
        backtest = BacktestResult(
            user_id=1,  # Replace with actual user
            strategy_name=strategy,
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial_cash,
            final_value=equity_curve[-1],
            total_return=total_return,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            total_trades=int(trades),
            strategy_params={"sma_short": 10, "sma_long": 30},
            equity_curve=equity_curve,
            created_at=datetime.now()
        )
        session.add(backtest)
        session.commit()
        results[symbol] = {
            "total_return": total_return,
            "win_rate": win_rate,
            "equity_curve": equity_curve,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "trades": int(trades)
        }
    session.close()
    return results
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
import backtrader as bt
import quantstats as qs
from datetime import datetime, timedelta
import logging
from sqlalchemy.orm import Session
from database.models import BacktestResult, User
from database.database import SessionLocal
from services.stock_data import stock_data_service
from services.technical_indicators import technical_indicator_service
from services.ml_prediction import ml_prediction_service

logger = logging.getLogger(__name__)

class BacktestingService:
    """Service for backtesting trading strategies."""
    
    def __init__(self):
        self.session = SessionLocal()
    
    def __del__(self):
        if hasattr(self, 'session'):
            self.session.close()
    
    def prepare_backtest_data(self, symbols: List[str], start_date: datetime, 
                            end_date: datetime) -> Dict[str, pd.DataFrame]:
        """Prepare data for backtesting."""
        try:
            backtest_data = {}
            
            for symbol in symbols:
                # Calculate required days
                days = (end_date - start_date).days + 100  # Extra buffer for indicators
                
                data = stock_data_service.get_stock_data(symbol, days=days)
                if data is not None and len(data) > 50:
                    # Filter by date range
                    data['timestamp'] = pd.to_datetime(data['timestamp'])
                    data = data[(data['timestamp'] >= start_date) & (data['timestamp'] <= end_date)]
                    
                    if len(data) > 20:  # Minimum data requirement
                        # Calculate technical indicators
                        indicators_df = technical_indicator_service.calculate_all_indicators(data)
                        backtest_data[symbol] = indicators_df
            
            return backtest_data
            
        except Exception as e:
            logger.error(f"Error preparing backtest data: {str(e)}")
            return {}
    
    def simple_moving_average_strategy(self, data: pd.DataFrame, short_window: int = 20, 
                                     long_window: int = 50) -> pd.DataFrame:
        """Simple Moving Average crossover strategy."""
        try:
            df = data.copy()
            
            # Calculate moving averages
            df['sma_short'] = df['close_price'].rolling(window=short_window).mean()
            df['sma_long'] = df['close_price'].rolling(window=long_window).mean()
            
            # Generate signals
            df['signal'] = 0
            df['signal'][short_window:] = np.where(
                df['sma_short'][short_window:] > df['sma_long'][short_window:], 1, 0
            )
            
            # Generate positions (1 for long, 0 for no position)
            df['position'] = df['signal'].diff()
            
            return df
            
        except Exception as e:
            logger.error(f"Error in SMA strategy: {str(e)}")
            return data
    
    def rsi_strategy(self, data: pd.DataFrame, rsi_period: int = 14, 
                    oversold: int = 30, overbought: int = 70) -> pd.DataFrame:
        """RSI-based trading strategy."""
        try:
            df = data.copy()
            
            # RSI should already be calculated
            if 'rsi' not in df.columns:
                logger.error("RSI not found in data")
                return data
            
            # Generate signals
            df['signal'] = 0
            df.loc[df['rsi'] < oversold, 'signal'] = 1  # Buy signal
            df.loc[df['rsi'] > overbought, 'signal'] = -1  # Sell signal
            
            # Generate positions
            df['position'] = df['signal'].diff()
            
            return df
            
        except Exception as e:
            logger.error(f"Error in RSI strategy: {str(e)}")
            return data
    
    def macd_strategy(self, data: pd.DataFrame) -> pd.DataFrame:
        """MACD-based trading strategy."""
        try:
            df = data.copy()
            
            # MACD should already be calculated
            if 'macd' not in df.columns or 'macd_signal' not in df.columns:
                logger.error("MACD indicators not found in data")
                return data
            
            # Generate signals
            df['signal'] = 0
            df.loc[df['macd'] > df['macd_signal'], 'signal'] = 1  # Buy signal
            df.loc[df['macd'] < df['macd_signal'], 'signal'] = -1  # Sell signal
            
            # Generate positions
            df['position'] = df['signal'].diff()
            
            return df
            
        except Exception as e:
            logger.error(f"Error in MACD strategy: {str(e)}")
            return data
    
    def bollinger_bands_strategy(self, data: pd.DataFrame) -> pd.DataFrame:
        """Bollinger Bands mean reversion strategy."""
        try:
            df = data.copy()
            
            # Bollinger Bands should already be calculated
            required_cols = ['bb_upper', 'bb_lower', 'bb_middle']
            if not all(col in df.columns for col in required_cols):
                logger.error("Bollinger Bands not found in data")
                return data
            
            # Generate signals
            df['signal'] = 0
            df.loc[df['close_price'] < df['bb_lower'], 'signal'] = 1  # Buy when below lower band
            df.loc[df['close_price'] > df['bb_upper'], 'signal'] = -1  # Sell when above upper band
            
            # Generate positions
            df['position'] = df['signal'].diff()
            
            return df
            
        except Exception as e:
            logger.error(f"Error in Bollinger Bands strategy: {str(e)}")
            return data
    
    def ml_prediction_strategy(self, data: pd.DataFrame, symbol: str, 
                             model_type: str = 'xgboost') -> pd.DataFrame:
        """ML prediction-based strategy."""
        try:
            df = data.copy()
            df['signal'] = 0
            df['ml_confidence'] = 0
            
            # Generate ML predictions for each row
            for i in range(50, len(df)):  # Start after enough data for indicators
                try:
                    # Get data up to current point
                    current_data = df.iloc[:i+1]
                    
                    # Make prediction (simplified - in practice, you'd use the trained model)
                    prediction_result = ml_prediction_service.predict(symbol, model_type)
                    
                    if prediction_result['success']:
                        prediction = prediction_result['prediction']
                        confidence = prediction_result['confidence']
                        
                        if prediction == 'BUY' and confidence > 0.6:
                            df.loc[df.index[i], 'signal'] = 1
                        elif prediction == 'SELL' and confidence > 0.6:
                            df.loc[df.index[i], 'signal'] = -1
                        
                        df.loc[df.index[i], 'ml_confidence'] = confidence
                        
                except Exception as e:
                    continue
            
            # Generate positions
            df['position'] = df['signal'].diff()
            
            return df
            
        except Exception as e:
            logger.error(f"Error in ML strategy: {str(e)}")
            return data
    
    def calculate_strategy_returns(self, data: pd.DataFrame, initial_capital: float = 10000,
                                 transaction_cost: float = 0.001) -> Dict[str, Any]:
        """Calculate returns and performance metrics for a strategy."""
        try:
            df = data.copy()
            
            if 'position' not in df.columns:
                logger.error("Position column not found in data")
                return {}
            
            # Calculate daily returns
            df['returns'] = df['close_price'].pct_change()
            
            # Calculate strategy returns
            df['strategy_returns'] = df['position'].shift(1) * df['returns']
            
            # Apply transaction costs
            df['trades'] = df['position'].abs()
            df['transaction_costs'] = df['trades'] * transaction_cost
            df['strategy_returns'] -= df['transaction_costs']
            
            # Calculate cumulative returns
            df['cumulative_returns'] = (1 + df['strategy_returns']).cumprod()
            df['cumulative_market_returns'] = (1 + df['returns']).cumprod()
            
            # Calculate portfolio value
            df['portfolio_value'] = initial_capital * df['cumulative_returns']
            
            # Performance metrics
            total_return = df['cumulative_returns'].iloc[-1] - 1
            market_return = df['cumulative_market_returns'].iloc[-1] - 1
            
            # Annualized metrics
            trading_days = len(df)
            years = trading_days / 252
            
            annualized_return = (1 + total_return) ** (1/years) - 1 if years > 0 else 0
            annualized_volatility = df['strategy_returns'].std() * np.sqrt(252)
            
            # Sharpe ratio
            risk_free_rate = 0.02  # 2% risk-free rate
            excess_return = annualized_return - risk_free_rate
            sharpe_ratio = excess_return / annualized_volatility if annualized_volatility > 0 else 0
            
            # Maximum drawdown
            rolling_max = df['cumulative_returns'].expanding().max()
            drawdown = (df['cumulative_returns'] - rolling_max) / rolling_max
            max_drawdown = drawdown.min()
            
            # Win rate
            winning_trades = (df['strategy_returns'] > 0).sum()
            total_trades = (df['trades'] > 0).sum()
            win_rate = winning_trades / total_trades if total_trades > 0 else 0
            
            # Calmar ratio
            calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
            
            return {
                'total_return': total_return,
                'annualized_return': annualized_return,
                'market_return': market_return,
                'excess_return': total_return - market_return,
                'volatility': annualized_volatility,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'calmar_ratio': calmar_ratio,
                'win_rate': win_rate,
                'total_trades': int(total_trades),
                'final_value': df['portfolio_value'].iloc[-1],
                'equity_curve': df[['timestamp', 'portfolio_value', 'cumulative_returns']].to_dict('records')
            }
            
        except Exception as e:
            logger.error(f"Error calculating strategy returns: {str(e)}")
            return {}
    
    def run_backtest(self, strategy_name: str, symbols: List[str], start_date: datetime,
                    end_date: datetime, initial_capital: float = 10000,
                    strategy_params: Dict[str, Any] = None, user_id: Optional[int] = None) -> Dict[str, Any]:
        """Run a complete backtest for a strategy."""
        try:
            if strategy_params is None:
                strategy_params = {}
            
            # Prepare data
            backtest_data = self.prepare_backtest_data(symbols, start_date, end_date)
            
            if not backtest_data:
                return {'success': False, 'error': 'No data available for backtesting'}
            
            results = {}
            
            for symbol, data in backtest_data.items():
                try:
                    # Apply strategy
                    if strategy_name == 'sma_crossover':
                        strategy_data = self.simple_moving_average_strategy(
                            data, 
                            strategy_params.get('short_window', 20),
                            strategy_params.get('long_window', 50)
                        )
                    elif strategy_name == 'rsi':
                        strategy_data = self.rsi_strategy(
                            data,
                            strategy_params.get('rsi_period', 14),
                            strategy_params.get('oversold', 30),
                            strategy_params.get('overbought', 70)
                        )
                    elif strategy_name == 'macd':
                        strategy_data = self.macd_strategy(data)
                    elif strategy_name == 'bollinger_bands':
                        strategy_data = self.bollinger_bands_strategy(data)
                    elif strategy_name == 'ml_prediction':
                        strategy_data = self.ml_prediction_strategy(
                            data, symbol, strategy_params.get('model_type', 'xgboost')
                        )
                    else:
                        logger.error(f"Unknown strategy: {strategy_name}")
                        continue
                    
                    # Calculate performance
                    performance = self.calculate_strategy_returns(
                        strategy_data, initial_capital, strategy_params.get('transaction_cost', 0.001)
                    )
                    
                    if performance:
                        results[symbol] = performance
                        
                except Exception as e:
                    logger.error(f"Error backtesting {symbol}: {str(e)}")
                    continue
            
            if not results:
                return {'success': False, 'error': 'Backtest failed for all symbols'}
            
            # Aggregate results for multiple symbols
            if len(results) > 1:
                aggregated_results = self.aggregate_backtest_results(results, initial_capital)
            else:
                aggregated_results = list(results.values())[0]
                aggregated_results['symbol'] = list(results.keys())[0]
            
            # Store results in database
            if user_id:
                self.store_backtest_results(
                    user_id, strategy_name, start_date, end_date,
                    initial_capital, aggregated_results, strategy_params
                )
            
            return {
                'success': True,
                'strategy_name': strategy_name,
                'symbols': symbols,
                'start_date': start_date.isoformat(),
                'end_date': end_date.isoformat(),
                'initial_capital': initial_capital,
                'strategy_params': strategy_params,
                'results': aggregated_results,
                'individual_results': results if len(results) > 1 else None
            }
            
        except Exception as e:
            logger.error(f"Error running backtest: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def aggregate_backtest_results(self, results: Dict[str, Dict], initial_capital: float) -> Dict[str, Any]:
        """Aggregate backtest results for multiple symbols."""
        try:
            # Equal weight allocation
            weight_per_symbol = 1.0 / len(results)
            capital_per_symbol = initial_capital * weight_per_symbol
            
            # Calculate weighted metrics
            total_return = 0
            total_trades = 0
            final_value = 0
            
            for symbol, result in results.items():
                symbol_final_value = result['final_value'] * weight_per_symbol
                total_return += result['total_return'] * weight_per_symbol
                total_trades += result['total_trades']
                final_value += symbol_final_value
            
            # Calculate portfolio-level metrics
            portfolio_return = (final_value - initial_capital) / initial_capital
            
            # Weighted average of other metrics
            sharpe_ratio = np.mean([r['sharpe_ratio'] for r in results.values()])
            max_drawdown = np.mean([r['max_drawdown'] for r in results.values()])
            win_rate = np.mean([r['win_rate'] for r in results.values()])
            volatility = np.mean([r['volatility'] for r in results.values()])
            
            return {
                'total_return': portfolio_return,
                'annualized_return': np.mean([r['annualized_return'] for r in results.values()]),
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'win_rate': win_rate,
                'total_trades': total_trades,
                'final_value': final_value,
                'symbols_count': len(results)
            }
            
        except Exception as e:
            logger.error(f"Error aggregating results: {str(e)}")
            return {}
    
    def store_backtest_results(self, user_id: int, strategy_name: str, start_date: datetime,
                             end_date: datetime, initial_capital: float, results: Dict[str, Any],
                             strategy_params: Dict[str, Any]):
        """Store backtest results in database."""
        try:
            backtest_result = BacktestResult(
                user_id=user_id,
                strategy_name=strategy_name,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                final_value=results.get('final_value', initial_capital),
                total_return=results.get('total_return', 0),
                sharpe_ratio=results.get('sharpe_ratio', 0),
                max_drawdown=results.get('max_drawdown', 0),
                win_rate=results.get('win_rate', 0),
                total_trades=results.get('total_trades', 0),
                strategy_params=strategy_params,
                equity_curve=results.get('equity_curve', [])
            )
            
            self.session.add(backtest_result)
            self.session.commit()
            
            logger.info(f"Stored backtest results for user {user_id}")
            
        except Exception as e:
            logger.error(f"Error storing backtest results: {str(e)}")
            self.session.rollback()
    
    def get_user_backtests(self, user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
        """Get user's backtest history."""
        try:
            backtests = self.session.query(BacktestResult).filter(
                BacktestResult.user_id == user_id
            ).order_by(BacktestResult.created_at.desc()).limit(limit).all()
            
            backtest_data = []
            for bt in backtests:
                backtest_data.append({
                    'id': bt.id,
                    'strategy_name': bt.strategy_name,
                    'start_date': bt.start_date,
                    'end_date': bt.end_date,
                    'initial_capital': bt.initial_capital,
                    'final_value': bt.final_value,
                    'total_return': bt.total_return,
                    'sharpe_ratio': bt.sharpe_ratio,
                    'max_drawdown': bt.max_drawdown,
                    'win_rate': bt.win_rate,
                    'total_trades': bt.total_trades,
                    'created_at': bt.created_at
                })
            
            return backtest_data
            
        except Exception as e:
            logger.error(f"Error getting user backtests: {str(e)}")
            return []

# Global instance
backtesting_service = BacktestingService()
