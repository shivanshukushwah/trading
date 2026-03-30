from fastapi import APIRouter, Depends, HTTPException, Query
from typing import List, Optional
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from database.database import get_db
from database.models import User
from middleware.security import get_current_user
from services.stock_data import stock_data_service
from services.technical_indicators import technical_indicators_service
from services.pattern_recognition import pattern_recognition_service
from schemas.schemas import StockDataResponse, TechnicalIndicatorsResponse

router = APIRouter(prefix="/api/stocks", tags=["stocks"])

@router.get("/search")
async def search_stocks(
    query: str = Query(..., description="Stock symbol or company name"),
    limit: int = Query(10, le=50),
    current_user: User = Depends(get_current_user)
):
    """Search for stocks by symbol or company name."""
    try:
        results = await stock_data_service.search_stocks(query, limit)
        return {"stocks": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{symbol}/data")
async def get_stock_data(
    symbol: str,
    period: str = Query("1y", description="Data period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)"),
    interval: str = Query("1d", description="Data interval (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)"),
    current_user: User = Depends(get_current_user)
):
    """Get historical stock data."""
    try:
        data = await stock_data_service.get_stock_data(symbol, period, interval)
        return {"symbol": symbol, "data": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{symbol}/realtime")
async def get_realtime_data(
    symbol: str,
    current_user: User = Depends(get_current_user)
):
    """Get real-time stock data."""
    try:
        data = await stock_data_service.get_realtime_data(symbol)
        return {"symbol": symbol, "data": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{symbol}/indicators")
async def get_technical_indicators(
    symbol: str,
    indicators: List[str] = Query(["rsi", "macd", "sma_20"], description="List of indicators to calculate"),
    period: str = Query("6mo", description="Data period"),
    current_user: User = Depends(get_current_user)
):
    """Get technical indicators for a stock."""
    try:
        data = await technical_indicators_service.calculate_indicators(symbol, indicators, period)
        return {"symbol": symbol, "indicators": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{symbol}/patterns")
async def get_candlestick_patterns(
    symbol: str,
    period: str = Query("3mo", description="Data period"),
    current_user: User = Depends(get_current_user)
):
    """Get candlestick patterns for a stock."""
    try:
        patterns = await pattern_recognition_service.detect_patterns(symbol, period)
        return {"symbol": symbol, "patterns": patterns}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{symbol}/signals")
async def get_trading_signals(
    symbol: str,
    current_user: User = Depends(get_current_user)
):
    """Get trading signals for a stock."""
    try:
        signals = await technical_indicators_service.generate_signals(symbol)
        return {"symbol": symbol, "signals": signals}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
