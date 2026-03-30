import pandas as pd
from pypfopt import EfficientFrontier, risk_models, expected_returns
from fastapi import APIRouter, HTTPException
import numpy as np
from fastapi import status
from fastapi.responses import JSONResponse
from services.portfolio_optimization import portfolio_optimization_service



# FastAPI Router Layer
from fastapi import APIRouter, Body

router = APIRouter()

@router.post("/portfolio/optimize")
def api_optimize_portfolio(
    symbols: list = Body(...),
    objective: str = Body("max_sharpe"),
    days: int = Body(252),
    target_return: float = Body(None),
    target_volatility: float = Body(None),
    total_value: float = Body(100000.0)
):
    """Flexible optimizer endpoint."""
    svc = portfolio_optimization_service
    if objective == "max_sharpe":
        result = svc.optimize_max_sharpe(symbols, days)
    elif objective == "min_volatility":
        result = svc.optimize_min_volatility(symbols, days)
    elif objective == "efficient_return" and target_return is not None:
        result = svc.optimize_efficient_return(symbols, target_return, days)
    elif objective == "efficient_risk" and target_volatility is not None:
        result = svc.optimize_efficient_risk(symbols, target_volatility, days)
    else:
        result = {'success': False, 'error': 'Invalid objective or missing target'}
    if not result.get('success', True):
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=result.get('error', 'Unknown error'))
    return result

@router.post("/portfolio/frontier")
def api_efficient_frontier(
    symbols: list = Body(...),
    days: int = Body(252),
    num_points: int = Body(20)
):
    svc = portfolio_optimization_service
    result = svc.calculate_efficient_frontier(symbols, days, num_points)
    if not result.get('success', True):
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=result.get('error', 'Unknown error'))
    return result

@router.post("/portfolio/discrete_allocation")
def api_discrete_allocation(
    weights: dict = Body(...),
    total_value: float = Body(100000.0)
):
    svc = portfolio_optimization_service
    result = svc.discrete_allocation(weights, total_value)
    if not result.get('success', True):
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=result.get('error', 'Unknown error'))
    return result

@router.post("/portfolio/black_litterman")
def api_black_litterman(
    symbols: list = Body(...),
    views: dict = Body(...),
    confidence: dict = Body(...),
    days: int = Body(252)
):
    svc = portfolio_optimization_service
    result = svc.black_litterman_optimization(symbols, views, confidence, days)
    if not result.get('success', True):
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=result.get('error', 'Unknown error'))
    return result
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pypfopt import EfficientFrontier, risk_models, expected_returns
from pypfopt.discrete_allocation import DiscreteAllocation, get_latest_prices
from pypfopt.objective_functions import L2_reg
import cvxpy as cp
from scipy.optimize import minimize
import logging
from services.stock_data import stock_data_service
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class PortfolioOptimizationService:
    """Service for portfolio optimization using Modern Portfolio Theory."""
    
    def __init__(self):
        pass
    
    def get_historical_data(self, symbols: List[str], days: int = 252) -> Optional[pd.DataFrame]:
        """Get historical price data for multiple symbols. Centralized price column mapping. Logs skipped symbols."""
        try:
            price_data = {}
            for symbol in symbols:
                data = stock_data_service.get_stock_data(symbol, days=days + 50)  # Extra buffer
                if data is not None and len(data) >= days:
                    # Centralized mapping for price columns
                    for col in ['adjusted_close', 'close_price', 'close']:
                        if col in data.columns:
                            prices = data[col]
                            break
                    else:
                        logger.warning(f"Skipping symbol {symbol}: no recognized price column.")
                        continue
                    price_data[symbol] = prices.tail(days)
                else:
                    logger.warning(f"Skipping symbol {symbol}: insufficient data.")
            if not price_data:
                return None
            df = pd.DataFrame(price_data)
            df = df.dropna()
            return df
        except Exception as e:
            logger.error(f"Error getting historical data: {str(e)}")
            return None
    def black_litterman_optimization(self, symbols: List[str], views: Dict[str, float], 
                                   confidence: Dict[str, float], days: int = 252) -> Dict[str, Any]:
        """Optimize portfolio using Black-Litterman model with investor views. Uses pseudo-inverse fallback for matrix math."""
        try:
            # Get historical data
            price_data = self.get_historical_data(symbols, days)
            if price_data is None or price_data.empty:
                return {'success': False, 'error': 'Insufficient historical data'}
            # Calculate market-implied returns (simplified approach)
            mu_market = self.calculate_expected_returns(price_data)
            S = self.calculate_risk_model(price_data)
            tau = 0.05  # Scaling factor
            # Create views matrix P and views vector Q
            P = np.zeros((len(views), len(symbols)))
            Q = np.zeros(len(views))
            view_idx = 0
            for symbol, view_return in views.items():
                if symbol in symbols:
                    symbol_idx = symbols.index(symbol)
                    P[view_idx, symbol_idx] = 1
                    Q[view_idx] = view_return
                    view_idx += 1
            # Confidence matrix (Omega)
            omega = np.diag([1/confidence.get(symbol, 1.0) for symbol in views.keys()])
            # Black-Litterman formula with pseudo-inverse fallback
            tau_S = tau * S.values
            try:
                M1 = np.linalg.inv(tau_S)
            except np.linalg.LinAlgError:
                M1 = np.linalg.pinv(tau_S)
            try:
                M2 = np.dot(P.T, np.dot(np.linalg.inv(omega), P))
            except np.linalg.LinAlgError:
                M2 = np.dot(P.T, np.dot(np.linalg.pinv(omega), P))
            try:
                M3 = np.dot(np.linalg.inv(tau_S), mu_market.values)
            except np.linalg.LinAlgError:
                M3 = np.dot(np.linalg.pinv(tau_S), mu_market.values)
            try:
                M4 = np.dot(P.T, np.dot(np.linalg.inv(omega), Q))
            except np.linalg.LinAlgError:
                M4 = np.dot(P.T, np.dot(np.linalg.pinv(omega), Q))
            try:
                mu_bl = np.dot(np.linalg.inv(M1 + M2), M3 + M4)
            except np.linalg.LinAlgError:
                mu_bl = np.dot(np.linalg.pinv(M1 + M2), M3 + M4)
            try:
                S_bl = np.linalg.inv(M1 + M2)
            except np.linalg.LinAlgError:
                S_bl = np.linalg.pinv(M1 + M2)
            mu_bl_series = pd.Series(mu_bl, index=symbols)
            S_bl_df = pd.DataFrame(S_bl, index=symbols, columns=symbols)
            ef = EfficientFrontier(mu_bl_series, S_bl_df)
            ef.add_objective(L2_reg, gamma=0.1)
            weights = ef.max_sharpe()
            cleaned_weights = ef.clean_weights()
            performance = ef.portfolio_performance(verbose=False)
            expected_return, volatility, sharpe_ratio = performance
            significant_weights = {k: v for k, v in cleaned_weights.items() if v > 0.001}
            # TODO: Add cumulative returns, Sortino ratio, max drawdown in future phases
            return {
                'success': True,
                'optimization_type': 'black_litterman',
                'weights': significant_weights,
                'expected_return': expected_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio,
                'views': views,
                'confidence': confidence
            }
        except Exception as e:
            logger.error(f"Error with Black-Litterman optimization: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def calculate_expected_returns(self, price_data: pd.DataFrame, method: str = 'mean_historical_return') -> pd.Series:
        """Calculate expected returns using various methods."""
        try:
            if method == 'mean_historical_return':
                return expected_returns.mean_historical_return(price_data, frequency=252)
            elif method == 'ema_historical_return':
                return expected_returns.ema_historical_return(price_data, frequency=252)
            elif method == 'capm_return':
                return expected_returns.capm_return(price_data, frequency=252)
            else:
                return expected_returns.mean_historical_return(price_data, frequency=252)
                
        except Exception as e:
            logger.error(f"Error calculating expected returns: {str(e)}")
            return pd.Series()
    
    def calculate_risk_model(self, price_data: pd.DataFrame, method: str = 'sample_cov') -> pd.DataFrame:
        """Calculate risk model (covariance matrix)."""
        try:
            if method == 'sample_cov':
                return risk_models.sample_cov(price_data, frequency=252)
            elif method == 'semicovariance':
                return risk_models.semicovariance(price_data, frequency=252)
            elif method == 'exp_cov':
                return risk_models.exp_cov(price_data, frequency=252)
            elif method == 'ledoit_wolf':
                return risk_models.CovarianceShrinkage(price_data).ledoit_wolf()
            else:
                return risk_models.sample_cov(price_data, frequency=252)
                
        except Exception as e:
            logger.error(f"Error calculating risk model: {str(e)}")
            return pd.DataFrame()
    
    def optimize_max_sharpe(self, symbols: List[str], days: int = 252, 
                           risk_free_rate: float = 0.02) -> Dict[str, Any]:
        """Optimize portfolio for maximum Sharpe ratio."""
        try:
            # Get historical data
            price_data = self.get_historical_data(symbols, days)
            if price_data is None or price_data.empty:
                return {'success': False, 'error': 'Insufficient historical data'}
            
            # Calculate expected returns and risk model
            mu = self.calculate_expected_returns(price_data)
            S = self.calculate_risk_model(price_data)
            
            # Optimize portfolio
            ef = EfficientFrontier(mu, S)
            ef.add_objective(L2_reg, gamma=0.1)  # L2 regularization
            
            weights = ef.max_sharpe(risk_free_rate=risk_free_rate)
            cleaned_weights = ef.clean_weights()
            
            # Calculate performance
            performance = ef.portfolio_performance(risk_free_rate=risk_free_rate, verbose=False)
            expected_return, volatility, sharpe_ratio = performance
            
            # Remove zero weights
            significant_weights = {k: v for k, v in cleaned_weights.items() if v > 0.001}
            
            return {
                'success': True,
                'optimization_type': 'max_sharpe',
                'weights': significant_weights,
                'expected_return': expected_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio,
                'risk_free_rate': risk_free_rate
            }
            
        except Exception as e:
            logger.error(f"Error optimizing for max Sharpe: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def optimize_min_volatility(self, symbols: List[str], days: int = 252) -> Dict[str, Any]:
        """Optimize portfolio for minimum volatility."""
        try:
            # Get historical data
            price_data = self.get_historical_data(symbols, days)
            if price_data is None or price_data.empty:
                return {'success': False, 'error': 'Insufficient historical data'}
            
            # Calculate expected returns and risk model
            mu = self.calculate_expected_returns(price_data)
            S = self.calculate_risk_model(price_data)
            
            # Optimize portfolio
            ef = EfficientFrontier(mu, S)
            ef.add_objective(L2_reg, gamma=0.1)
            
            weights = ef.min_volatility()
            cleaned_weights = ef.clean_weights()
            
            # Calculate performance
            performance = ef.portfolio_performance(verbose=False)
            expected_return, volatility, sharpe_ratio = performance
            
            # Remove zero weights
            significant_weights = {k: v for k, v in cleaned_weights.items() if v > 0.001}
            
            return {
                'success': True,
                'optimization_type': 'min_volatility',
                'weights': significant_weights,
                'expected_return': expected_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio
            }
            
        except Exception as e:
            logger.error(f"Error optimizing for min volatility: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def optimize_efficient_return(self, symbols: List[str], target_return: float, days: int = 252) -> Dict[str, Any]:
        """Optimize portfolio for a target return with minimum risk."""
        try:
            # Get historical data
            price_data = self.get_historical_data(symbols, days)
            if price_data is None or price_data.empty:
                return {'success': False, 'error': 'Insufficient historical data'}
            
            # Calculate expected returns and risk model
            mu = self.calculate_expected_returns(price_data)
            S = self.calculate_risk_model(price_data)
            
            # Optimize portfolio
            ef = EfficientFrontier(mu, S)
            ef.add_objective(L2_reg, gamma=0.1)
            
            weights = ef.efficient_return(target_return)
            cleaned_weights = ef.clean_weights()
            
            # Calculate performance
            performance = ef.portfolio_performance(verbose=False)
            expected_return, volatility, sharpe_ratio = performance
            
            # Remove zero weights
            significant_weights = {k: v for k, v in cleaned_weights.items() if v > 0.001}
            
            return {
                'success': True,
                'optimization_type': 'efficient_return',
                'target_return': target_return,
                'weights': significant_weights,
                'expected_return': expected_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio
            }
            
        except Exception as e:
            logger.error(f"Error optimizing for efficient return: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def optimize_efficient_risk(self, symbols: List[str], target_volatility: float, days: int = 252) -> Dict[str, Any]:
        """Optimize portfolio for a target volatility with maximum return."""
        try:
            # Get historical data
            price_data = self.get_historical_data(symbols, days)
            if price_data is None or price_data.empty:
                return {'success': False, 'error': 'Insufficient historical data'}
            
            # Calculate expected returns and risk model
            mu = self.calculate_expected_returns(price_data)
            S = self.calculate_risk_model(price_data)
            
            # Optimize portfolio
            ef = EfficientFrontier(mu, S)
            ef.add_objective(L2_reg, gamma=0.1)
            
            weights = ef.efficient_risk(target_volatility)
            cleaned_weights = ef.clean_weights()
            
            # Calculate performance
            performance = ef.portfolio_performance(verbose=False)
            expected_return, volatility, sharpe_ratio = performance
            
            # Remove zero weights
            significant_weights = {k: v for k, v in cleaned_weights.items() if v > 0.001}
            
            return {
                'success': True,
                'optimization_type': 'efficient_risk',
                'target_volatility': target_volatility,
                'weights': significant_weights,
                'expected_return': expected_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio
            }
            
        except Exception as e:
            logger.error(f"Error optimizing for efficient risk: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def calculate_efficient_frontier(self, symbols: List[str], days: int = 252, 
                                   num_points: int = 20) -> Dict[str, Any]:
        """Calculate the efficient frontier."""
        try:
            # Get historical data
            price_data = self.get_historical_data(symbols, days)
            if price_data is None or price_data.empty:
                return {'success': False, 'error': 'Insufficient historical data'}
            
            # Calculate expected returns and risk model
            mu = self.calculate_expected_returns(price_data)
            S = self.calculate_risk_model(price_data)
            
            # Calculate efficient frontier points
            min_vol_port = self.optimize_min_volatility(symbols, days)
            max_sharpe_port = self.optimize_max_sharpe(symbols, days)
            
            if not (min_vol_port['success'] and max_sharpe_port['success']):
                return {'success': False, 'error': 'Failed to calculate key portfolios'}
            
            # Generate return targets
            min_return = min_vol_port['expected_return']
            max_return = max(mu) * 0.8  # Conservative upper bound
            
            returns = np.linspace(min_return, max_return, num_points)
            
            frontier_points = []
            for target_return in returns:
                try:
                    ef = EfficientFrontier(mu, S)
                    ef.add_objective(L2_reg, gamma=0.1)
                    weights = ef.efficient_return(target_return)
                    performance = ef.portfolio_performance(verbose=False)
                    
                    frontier_points.append({
                        'return': performance[0],
                        'volatility': performance[1],
                        'sharpe_ratio': performance[2]
                    })
                except:
                    continue
            
            return {
                'success': True,
                'frontier_points': frontier_points,
                'min_volatility_portfolio': min_vol_port,
                'max_sharpe_portfolio': max_sharpe_port
            }
            
        except Exception as e:
            logger.error(f"Error calculating efficient frontier: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def discrete_allocation(self, weights: Dict[str, float], total_value: float) -> Dict[str, Any]:
        """Convert portfolio weights to discrete share allocations."""
        try:
            symbols = list(weights.keys())
            
            # Get latest prices
            latest_prices = {}
            for symbol in symbols:
                price_data = stock_data_service.fetch_real_time_price(symbol)
                if price_data:
                    latest_prices[symbol] = price_data['current_price']
                else:
                    # Fallback to historical data
                    hist_data = stock_data_service.get_stock_data(symbol, days=5)
                    if hist_data is not None and not hist_data.empty:
                        latest_prices[symbol] = hist_data['close_price'].iloc[-1]
            
            if not latest_prices:
                return {'success': False, 'error': 'Unable to get current prices'}
            
            # Convert to pandas Series
            latest_prices_series = pd.Series(latest_prices)
            
            # Calculate discrete allocation
            da = DiscreteAllocation(weights, latest_prices_series, total_portfolio_value=total_value)
            allocation, leftover = da.greedy_portfolio()
            
            # Calculate allocation details
            allocation_details = {}
            total_allocated = 0
            
            for symbol, shares in allocation.items():
                price = latest_prices[symbol]
                value = shares * price
                weight = (value / total_value) * 100
                
                allocation_details[symbol] = {
                    'shares': shares,
                    'price': price,
                    'value': value,
                    'weight': weight,
                    'target_weight': weights.get(symbol, 0) * 100
                }
                
                total_allocated += value
            
            return {
                'success': True,
                'allocation': allocation_details,
                'total_allocated': total_allocated,
                'leftover_cash': leftover,
                'allocation_efficiency': (total_allocated / total_value) * 100
            }
            
        except Exception as e:
            logger.error(f"Error calculating discrete allocation: {str(e)}")
            return {'success': False, 'error': str(e)}
    

# Global instance
portfolio_optimization_service = PortfolioOptimizationService()
