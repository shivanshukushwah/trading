from fastapi import APIRouter, Depends, HTTPException, Query
from typing import List, Optional
from database.models import User
from middleware.security import get_current_user
from services.news_sentiment import news_sentiment_service
from services.alert_system import alert_system
from services.event_calendar import event_calendar

router = APIRouter(prefix="/api/news-alerts", tags=["news-alerts"])

@router.get("/news/{symbol}")
async def get_stock_news(
    symbol: str,
    limit: int = Query(20, le=100),
    current_user: User = Depends(get_current_user)
):
    """Get news articles for a stock."""
    try:
        news = await news_sentiment_service.get_stock_news(symbol, limit)
        return {"symbol": symbol, "news": news}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/sentiment/{symbol}")
async def get_sentiment_analysis(
    symbol: str,
    current_user: User = Depends(get_current_user)
):
    """Get sentiment analysis for a stock."""
    try:
        sentiment = await news_sentiment_service.analyze_stock_sentiment(symbol)
        return {"symbol": symbol, "sentiment": sentiment}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/alerts/create")
async def create_alert(
    stock_symbol: str,
    alert_type: str,
    condition: str,
    target_value: Optional[float] = None,
    current_user: User = Depends(get_current_user)
):
    """Create a new alert."""
    try:
        alert_id = await alert_system.create_alert(
            user_id=current_user.id,
            stock_symbol=stock_symbol,
            alert_type=alert_type,
            condition=condition,
            target_value=target_value
        )
        return {"alert_id": alert_id, "message": "Alert created successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/alerts")
async def get_user_alerts(
    current_user: User = Depends(get_current_user)
):
    """Get all alerts for the current user."""
    try:
        alerts = await alert_system.get_user_alerts(current_user.id)
        return {"alerts": alerts}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/alerts/{alert_id}")
async def delete_alert(
    alert_id: int,
    current_user: User = Depends(get_current_user)
):
    """Delete an alert."""
    try:
        success = await alert_system.delete_alert(alert_id, current_user.id)
        if success:
            return {"message": "Alert deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Alert not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/events/{symbol}")
async def get_stock_events(
    symbol: str,
    days_ahead: int = Query(30, le=90),
    current_user: User = Depends(get_current_user)
):
    """Get upcoming events for a stock."""
    try:
        events = await event_calendar.get_events_for_symbol(symbol, days_ahead)
        return {"symbol": symbol, "events": events}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/events/earnings")
async def get_earnings_calendar(
    days_ahead: int = Query(7, le=30),
    current_user: User = Depends(get_current_user)
):
    """Get earnings calendar."""
    try:
        earnings = await event_calendar.fetch_earnings_calendar(days_ahead)
        return {"earnings": earnings}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/events/economic")
async def get_economic_calendar(
    days_ahead: int = Query(7, le=30),
    current_user: User = Depends(get_current_user)
):
    """Get economic events calendar."""
    try:
        events = await event_calendar.fetch_economic_calendar(days_ahead)
        return {"events": events}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
