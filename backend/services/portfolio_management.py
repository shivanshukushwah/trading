import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timedelta
from database.models import Portfolio, Holding, Transaction, Stock, User
from database.database import SessionLocal
from services.stock_data import stock_data_service
import logging

logger = logging.getLogger(__name__)

class PortfolioManagementService:
    """Service for managing user portfolios."""
    
    def __init__(self):
        self.session = SessionLocal()
    
    def __del__(self):
        if hasattr(self, 'session'):
            self.session.close()
    
    def create_portfolio(self, user_id: int, name: str, initial_cash: float = 10000.0) -> Dict[str, Any]:
        """Create a new portfolio for a user."""
        try:
            portfolio = Portfolio(
                user_id=user_id,
                name=name,
                cash_balance=initial_cash,
                total_value=initial_cash
            )
            
            self.session.add(portfolio)
            self.session.commit()
            self.session.refresh(portfolio)
            
            logger.info(f"Created portfolio '{name}' for user {user_id}")
            
            return {
                'success': True,
                'portfolio_id': portfolio.id,
                'name': portfolio.name,
                'initial_cash': initial_cash
            }
            
        except Exception as e:
            logger.error(f"Error creating portfolio: {str(e)}")
            self.session.rollback()
            return {'success': False, 'error': str(e)}
    
    def get_portfolio(self, portfolio_id: int, user_id: int) -> Optional[Dict[str, Any]]:
        """Get portfolio details with current values."""
        try:
            portfolio = self.session.query(Portfolio).filter(
                Portfolio.id == portfolio_id,
                Portfolio.user_id == user_id
            ).first()
            
            if not portfolio:
                return None
            
            # Get holdings with current values
            holdings = self.get_portfolio_holdings(portfolio_id)
            
            # Calculate total portfolio value
            total_holdings_value = sum(h['current_value'] for h in holdings if h['current_value'])
            total_value = portfolio.cash_balance + total_holdings_value
            
            # Update portfolio total value
            portfolio.total_value = total_value
            self.session.commit()
            
            # Get performance metrics
            performance = self.calculate_portfolio_performance(portfolio_id)
            
            return {
                'id': portfolio.id,
                'name': portfolio.name,
                'cash_balance': portfolio.cash_balance,
                'total_value': total_value,
                'holdings_value': total_holdings_value,
                'holdings': holdings,
                'performance': performance,
                'created_at': portfolio.created_at,
                'updated_at': portfolio.updated_at
            }
            
        except Exception as e:
            logger.error(f"Error getting portfolio {portfolio_id}: {str(e)}")
            return None
    
    def get_portfolio_holdings(self, portfolio_id: int) -> List[Dict[str, Any]]:
        """Get all holdings in a portfolio with current values."""
        try:
            holdings = self.session.query(Holding, Stock).join(
                Stock, Holding.stock_id == Stock.id
            ).filter(Holding.portfolio_id == portfolio_id).all()
            
            holdings_data = []
            
            for holding, stock in holdings:
                if holding.quantity == 0:
                    continue
                
                # Get current price
                current_price_data = stock_data_service.fetch_real_time_price(stock.symbol)
                current_price = current_price_data['current_price'] if current_price_data else holding.average_cost
                
                current_value = holding.quantity * current_price
                unrealized_pnl = current_value - (holding.quantity * holding.average_cost)
                unrealized_pnl_pct = (unrealized_pnl / (holding.quantity * holding.average_cost)) * 100
                
                # Update holding with current values
                holding.current_value = current_value
                holding.unrealized_pnl = unrealized_pnl
                
                holdings_data.append({
                    'stock_symbol': stock.symbol,
                    'stock_name': stock.name,
                    'quantity': holding.quantity,
                    'average_cost': holding.average_cost,
                    'current_price': current_price,
                    'current_value': current_value,
                    'unrealized_pnl': unrealized_pnl,
                    'unrealized_pnl_pct': unrealized_pnl_pct,
                    'weight': 0  # Will be calculated later
                })
            
            # Calculate weights
            total_value = sum(h['current_value'] for h in holdings_data)
            if total_value > 0:
                for holding in holdings_data:
                    holding['weight'] = (holding['current_value'] / total_value) * 100
            
            self.session.commit()
            return holdings_data
            
        except Exception as e:
            logger.error(f"Error getting holdings for portfolio {portfolio_id}: {str(e)}")
            return []
    
    def execute_trade(self, portfolio_id: int, user_id: int, symbol: str, 
                     transaction_type: str, quantity: float, price: Optional[float] = None) -> Dict[str, Any]:
        """Execute a buy or sell transaction."""
        try:
            # Validate portfolio ownership
            portfolio = self.session.query(Portfolio).filter(
                Portfolio.id == portfolio_id,
                Portfolio.user_id == user_id
            ).first()
            
            if not portfolio:
                return {'success': False, 'error': 'Portfolio not found'}
            
            # Get stock
            stock = self.session.query(Stock).filter(Stock.symbol == symbol).first()
            if not stock:
                return {'success': False, 'error': 'Stock not found'}
            
            # Get current price if not provided
            if price is None:
                price_data = stock_data_service.fetch_real_time_price(symbol)
                if not price_data:
                    return {'success': False, 'error': 'Unable to get current price'}
                price = price_data['current_price']
            
            total_amount = quantity * price
            fees = total_amount * 0.001  # 0.1% transaction fee
            
            if transaction_type.upper() == 'BUY':
                # Check if enough cash
                if portfolio.cash_balance < (total_amount + fees):
                    return {'success': False, 'error': 'Insufficient cash balance'}
                
                # Update cash balance
                portfolio.cash_balance -= (total_amount + fees)
                
                # Update or create holding
                holding = self.session.query(Holding).filter(
                    Holding.portfolio_id == portfolio_id,
                    Holding.stock_id == stock.id
                ).first()
                
                if holding:
                    # Update existing holding
                    total_cost = (holding.quantity * holding.average_cost) + total_amount
                    holding.quantity += quantity
                    holding.average_cost = total_cost / holding.quantity
                else:
                    # Create new holding
                    holding = Holding(
                        portfolio_id=portfolio_id,
                        stock_id=stock.id,
                        quantity=quantity,
                        average_cost=price
                    )
                    self.session.add(holding)
                
            elif transaction_type.upper() == 'SELL':
                # Check if enough shares
                holding = self.session.query(Holding).filter(
                    Holding.portfolio_id == portfolio_id,
                    Holding.stock_id == stock.id
                ).first()
                
                if not holding or holding.quantity < quantity:
                    return {'success': False, 'error': 'Insufficient shares'}
                
                # Update cash balance
                portfolio.cash_balance += (total_amount - fees)
                
                # Update holding
                holding.quantity -= quantity
                
                # Remove holding if quantity is zero
                if holding.quantity == 0:
                    self.session.delete(holding)
            
            else:
                return {'success': False, 'error': 'Invalid transaction type'}
            
            # Create transaction record
            transaction = Transaction(
                portfolio_id=portfolio_id,
                stock_id=stock.id,
                transaction_type=transaction_type.upper(),
                quantity=quantity,
                price=price,
                total_amount=total_amount,
                fees=fees
            )
            
            self.session.add(transaction)
            self.session.commit()
            
            logger.info(f"Executed {transaction_type} of {quantity} {symbol} at ${price}")
            
            return {
                'success': True,
                'transaction_id': transaction.id,
                'transaction_type': transaction_type.upper(),
                'symbol': symbol,
                'quantity': quantity,
                'price': price,
                'total_amount': total_amount,
                'fees': fees,
                'new_cash_balance': portfolio.cash_balance
            }
            
        except Exception as e:
            logger.error(f"Error executing trade: {str(e)}")
            self.session.rollback()
            return {'success': False, 'error': str(e)}
    
    def get_transaction_history(self, portfolio_id: int, user_id: int, limit: int = 50) -> List[Dict[str, Any]]:
        """Get transaction history for a portfolio."""
        try:
            # Validate portfolio ownership
            portfolio = self.session.query(Portfolio).filter(
                Portfolio.id == portfolio_id,
                Portfolio.user_id == user_id
            ).first()
            
            if not portfolio:
                return []
            
            transactions = self.session.query(Transaction, Stock).join(
                Stock, Transaction.stock_id == Stock.id
            ).filter(
                Transaction.portfolio_id == portfolio_id
            ).order_by(Transaction.timestamp.desc()).limit(limit).all()
            
            transaction_data = []
            for transaction, stock in transactions:
                transaction_data.append({
                    'id': transaction.id,
                    'symbol': stock.symbol,
                    'stock_name': stock.name,
                    'transaction_type': transaction.transaction_type,
                    'quantity': transaction.quantity,
                    'price': transaction.price,
                    'total_amount': transaction.total_amount,
                    'fees': transaction.fees,
                    'timestamp': transaction.timestamp
                })
            
            return transaction_data
            
        except Exception as e:
            logger.error(f"Error getting transaction history: {str(e)}")
            return []
    
    def calculate_portfolio_performance(self, portfolio_id: int) -> Dict[str, Any]:
        """Calculate portfolio performance metrics."""
        try:
            # Get all transactions
            transactions = self.session.query(Transaction, Stock).join(
                Stock, Transaction.stock_id == Stock.id
            ).filter(Transaction.portfolio_id == portfolio_id).order_by(Transaction.timestamp).all()
            
            if not transactions:
                return {
                    'total_return': 0.0,
                    'total_return_pct': 0.0,
                    'realized_pnl': 0.0,
                    'unrealized_pnl': 0.0,
                    'total_invested': 0.0,
                    'total_fees': 0.0
                }
            
            # Calculate metrics
            total_invested = 0.0
            total_fees = 0.0
            realized_pnl = 0.0
            
            # Track cost basis for realized P&L calculation
            cost_basis = {}
            
            for transaction, stock in transactions:
                symbol = stock.symbol
                
                if transaction.transaction_type == 'BUY':
                    total_invested += transaction.total_amount
                    total_fees += transaction.fees
                    
                    # Update cost basis
                    if symbol not in cost_basis:
                        cost_basis[symbol] = {'quantity': 0, 'total_cost': 0}
                    
                    cost_basis[symbol]['quantity'] += transaction.quantity
                    cost_basis[symbol]['total_cost'] += transaction.total_amount
                
                elif transaction.transaction_type == 'SELL':
                    total_fees += transaction.fees
                    
                    # Calculate realized P&L
                    if symbol in cost_basis and cost_basis[symbol]['quantity'] > 0:
                        avg_cost = cost_basis[symbol]['total_cost'] / cost_basis[symbol]['quantity']
                        realized_pnl += (transaction.price - avg_cost) * transaction.quantity
                        
                        # Update cost basis
                        cost_basis[symbol]['quantity'] -= transaction.quantity
                        cost_basis[symbol]['total_cost'] -= avg_cost * transaction.quantity
            
            # Get current portfolio value
            portfolio = self.session.query(Portfolio).filter(Portfolio.id == portfolio_id).first()
            current_value = portfolio.total_value if portfolio else 0
            
            # Calculate unrealized P&L
            holdings = self.get_portfolio_holdings(portfolio_id)
            unrealized_pnl = sum(h['unrealized_pnl'] for h in holdings if h['unrealized_pnl'])
            
            # Calculate returns
            if total_invested > 0:
                total_return = current_value - total_invested
                total_return_pct = (total_return / total_invested) * 100
            else:
                total_return = 0.0
                total_return_pct = 0.0
            
            return {
                'total_return': total_return,
                'total_return_pct': total_return_pct,
                'realized_pnl': realized_pnl,
                'unrealized_pnl': unrealized_pnl,
                'total_invested': total_invested,
                'total_fees': total_fees,
                'current_value': current_value
            }
            
        except Exception as e:
            logger.error(f"Error calculating portfolio performance: {str(e)}")
            return {}
    
    def get_portfolio_allocation(self, portfolio_id: int) -> Dict[str, Any]:
        """Get portfolio allocation by sector, market cap, etc."""
        try:
            holdings = self.session.query(Holding, Stock).join(
                Stock, Holding.stock_id == Stock.id
            ).filter(Holding.portfolio_id == portfolio_id).all()
            
            if not holdings:
                return {}
            
            # Calculate total value
            total_value = 0
            sector_allocation = {}
            market_cap_allocation = {'Large': 0, 'Mid': 0, 'Small': 0}
            
            for holding, stock in holdings:
                if holding.quantity == 0:
                    continue
                
                # Get current price
                current_price_data = stock_data_service.fetch_real_time_price(stock.symbol)
                current_price = current_price_data['current_price'] if current_price_data else holding.average_cost
                
                holding_value = holding.quantity * current_price
                total_value += holding_value
                
                # Sector allocation
                sector = stock.sector or 'Unknown'
                sector_allocation[sector] = sector_allocation.get(sector, 0) + holding_value
                
                # Market cap allocation
                market_cap = stock.market_cap or 0
                if market_cap > 10_000_000_000:  # > 10B
                    market_cap_allocation['Large'] += holding_value
                elif market_cap > 2_000_000_000:  # 2B - 10B
                    market_cap_allocation['Mid'] += holding_value
                else:
                    market_cap_allocation['Small'] += holding_value
            
            # Convert to percentages
            if total_value > 0:
                sector_allocation = {k: (v / total_value) * 100 for k, v in sector_allocation.items()}
                market_cap_allocation = {k: (v / total_value) * 100 for k, v in market_cap_allocation.items()}
            
            return {
                'sector_allocation': sector_allocation,
                'market_cap_allocation': market_cap_allocation,
                'total_value': total_value
            }
            
        except Exception as e:
            logger.error(f"Error getting portfolio allocation: {str(e)}")
            return {}
    
    def rebalance_portfolio(self, portfolio_id: int, user_id: int, target_weights: Dict[str, float]) -> Dict[str, Any]:
        """Rebalance portfolio to target weights."""
        try:
            # Validate portfolio ownership
            portfolio = self.session.query(Portfolio).filter(
                Portfolio.id == portfolio_id,
                Portfolio.user_id == user_id
            ).first()
            
            if not portfolio:
                return {'success': False, 'error': 'Portfolio not found'}
            
            # Get current holdings
            holdings = self.get_portfolio_holdings(portfolio_id)
            current_total_value = portfolio.total_value
            
            rebalance_trades = []
            
            for symbol, target_weight in target_weights.items():
                target_value = current_total_value * (target_weight / 100)
                
                # Find current holding
                current_holding = next((h for h in holdings if h['stock_symbol'] == symbol), None)
                current_value = current_holding['current_value'] if current_holding else 0
                current_price = current_holding['current_price'] if current_holding else None
                
                # Get current price if not available
                if current_price is None:
                    price_data = stock_data_service.fetch_real_time_price(symbol)
                    if not price_data:
                        continue
                    current_price = price_data['current_price']
                
                # Calculate required trade
                value_difference = target_value - current_value
                quantity_difference = value_difference / current_price
                
                if abs(quantity_difference) > 0.01:  # Only trade if significant difference
                    trade_type = 'BUY' if quantity_difference > 0 else 'SELL'
                    trade_quantity = abs(quantity_difference)
                    
                    rebalance_trades.append({
                        'symbol': symbol,
                        'type': trade_type,
                        'quantity': trade_quantity,
                        'price': current_price,
                        'current_weight': (current_value / current_total_value) * 100,
                        'target_weight': target_weight
                    })
            
            return {
                'success': True,
                'rebalance_trades': rebalance_trades,
                'total_trades': len(rebalance_trades)
            }
            
        except Exception as e:
            logger.error(f"Error rebalancing portfolio: {str(e)}")
            return {'success': False, 'error': str(e)}

# Global instance
portfolio_service = PortfolioManagementService()
