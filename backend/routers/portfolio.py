from fastapi import APIRouter, Depends, HTTPException, Query
from typing import List, Dict, Any
from sqlalchemy.orm import Session
from database.database import get_db
from database.models import User
from middleware.security import get_current_user
from services.portfolio_management import portfolio_service
from services.portfolio_optimization import portfolio_optimizer
from services.backtesting import backtesting_service
from schemas.schemas import PortfolioCreateRequest, BacktestRequest

router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])

@router.post("/create")
async def create_portfolio(
    name: str,
    description: str = "",
    initial_cash: float = 100000.0,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create a new portfolio."""
    try:
        portfolio_id = await portfolio_service.create_portfolio(
            user_id=current_user.id,
            name=name,
            description=description,
            initial_cash=initial_cash
        )
        return {"portfolio_id": portfolio_id, "message": "Portfolio created successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/")
async def get_user_portfolios(
    current_user: User = Depends(get_current_user)
):
    """Get all portfolios for the current user."""
    try:
        portfolios = await portfolio_service.get_user_portfolios(current_user.id)
        return {"portfolios": portfolios}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{portfolio_id}")
async def get_portfolio(
    portfolio_id: int,
    current_user: User = Depends(get_current_user)
):
    """Get portfolio details."""
    try:
        portfolio = await portfolio_service.get_portfolio(portfolio_id, current_user.id)
        return {"portfolio": portfolio}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{portfolio_id}/buy")
async def buy_stock(
    portfolio_id: int,
    symbol: str,
    quantity: int,
    current_user: User = Depends(get_current_user)
):
    """Buy stock in portfolio."""
    try:
        transaction = await portfolio_service.buy_stock(portfolio_id, symbol, quantity, current_user.id)
        return {"transaction": transaction, "message": "Stock purchased successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{portfolio_id}/sell")
async def sell_stock(
    portfolio_id: int,
    symbol: str,
    quantity: int,
    current_user: User = Depends(get_current_user)
):
    """Sell stock from portfolio."""
    try:
        transaction = await portfolio_service.sell_stock(portfolio_id, symbol, quantity, current_user.id)
        return {"transaction": transaction, "message": "Stock sold successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{portfolio_id}/performance")
async def get_portfolio_performance(
    portfolio_id: int,
    current_user: User = Depends(get_current_user)
):
    """Get portfolio performance metrics."""
    try:
        performance = await portfolio_service.calculate_performance(portfolio_id, current_user.id)
        return {"performance": performance}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/optimize")
async def optimize_portfolio(
    symbols: List[str],
    optimization_type: str = Query("max_sharpe", description="Optimization type (max_sharpe, min_volatility, efficient_frontier)"),
    current_user: User = Depends(get_current_user)
):
    """Optimize portfolio allocation."""
    try:
        result = await portfolio_optimizer.optimize_portfolio(symbols, optimization_type)
        return {"optimization": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/backtest")
async def run_backtest(
    symbols: List[str],
    strategy: str = Query("sma_crossover", description="Strategy to backtest"),
    start_date: str = "2023-01-01",
    end_date: str = "2024-01-01",
    initial_cash: float = 100000.0,
    current_user: User = Depends(get_current_user)
):
    """Run portfolio backtest."""
    try:
        result = await backtesting_service.run_backtest(
            symbols=symbols,
            strategy=strategy,
            start_date=start_date,
            end_date=end_date,
            initial_cash=initial_cash
        )
        return {"backtest": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
