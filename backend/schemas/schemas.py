# Alert schemas
class AlertType(str, Enum):
    PRICE = "PRICE"
    VOLUME = "VOLUME"
    INDICATOR = "INDICATOR"

class NotificationMethod(str, Enum):
    EMAIL = "EMAIL"
    TELEGRAM = "TELEGRAM"
    SMS = "SMS"

class AlertCreate(BaseModel):
    user_id: int
    symbol: str
    alert_type: AlertType
    threshold: float
    notification_method: NotificationMethod = NotificationMethod.EMAIL
    is_active: bool = True

class AlertResponse(BaseModel):
    id: int
    user_id: int
    symbol: str
    alert_type: AlertType
    threshold: float
    notification_method: NotificationMethod
    is_active: bool
    created_at: datetime
    updated_at: datetime
    class Config:
        from_attributes = True
# Portfolio Optimization Response Schemas
from pydantic import Field

class PortfolioWeightsResponse(BaseModel):
    weights: Dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    # Optionally add these in future:
    # cumulative_returns: Optional[float] = None
    # sortino_ratio: Optional[float] = None
    # max_drawdown: Optional[float] = None

class PortfolioFrontierPoint(BaseModel):
    expected_return: float
    volatility: float
    sharpe_ratio: float
    weights: Dict[str, float]

class PortfolioFrontierResponse(BaseModel):
    points: List[PortfolioFrontierPoint]

class DiscreteAllocationDetail(BaseModel):
    shares: int
    price: float
    value: float
    weight: float
    target_weight: float

class PortfolioDiscreteAllocationResponse(BaseModel):
    allocation: Dict[str, DiscreteAllocationDetail]
    total_allocated: float
    leftover_cash: float
    allocation_efficiency: float

class BlackLittermanResponse(PortfolioWeightsResponse):
    optimization_type: str = Field(default="black_litterman")
    views: Dict[str, float]
    confidence: Dict[str, float]
# Portfolio Optimization Request Schemas
class PortfolioOptimizeRequest(BaseModel):
    symbols: List[str]
    objective: str = "max_sharpe"  # max_sharpe, min_volatility, efficient_return, efficient_risk
    days: int = 252
    target_return: Optional[float] = None
    target_volatility: Optional[float] = None
    total_value: float = 100000.0

class PortfolioFrontierRequest(BaseModel):
    symbols: List[str]
    days: int = 252
    num_points: int = 20

class PortfolioDiscreteAllocationRequest(BaseModel):
    weights: Dict[str, float]
    total_value: float = 100000.0

class BlackLittermanRequest(BaseModel):
    symbols: List[str]
    views: Dict[str, float]
    confidence: Dict[str, float]
    days: int = 252
from pydantic import BaseModel, EmailStr
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum

# User schemas
class UserBase(BaseModel):
    email: EmailStr
    username: str

class UserCreate(UserBase):
    password: str

class UserResponse(UserBase):
    id: int
    is_active: bool
    is_premium: bool
    created_at: datetime
    
    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: Optional[str] = None

# Stock schemas
class StockBase(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None
    industry: Optional[str] = None

class StockCreate(StockBase):
    pass

class StockResponse(StockBase):
    id: int
    market_cap: Optional[float] = None
    is_active: bool
    created_at: datetime
    
    class Config:
        from_attributes = True

class StockDataResponse(BaseModel):
    timestamp: datetime
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: int
    adjusted_close: Optional[float] = None
    
    class Config:
        from_attributes = True

# Technical Indicators
class TechnicalIndicatorResponse(BaseModel):
    timestamp: datetime
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    ema_12: Optional[float] = None
    ema_26: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    
    class Config:
        from_attributes = True

# Prediction schemas
class PredictionType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"

class PredictionCreate(BaseModel):
    stock_id: int
    time_horizon: str = "1D"

class PredictionResponse(BaseModel):
    id: int
    prediction_type: PredictionType
    confidence: float
    target_price: Optional[float] = None
    time_horizon: str
    model_used: str
    explanation: Optional[str] = None
    created_at: datetime
    
    class Config:
        from_attributes = True

# Portfolio schemas
class PortfolioCreate(BaseModel):
    name: str
    initial_cash: float = 10000.0

class PortfolioResponse(BaseModel):
    id: int
    name: str
    total_value: float
    cash_balance: float
    holdings: List['HoldingResponse'] = []
    created_at: datetime
    class Config:
        from_attributes = True

# Forward reference fix for PortfolioResponse
PortfolioResponse.update_forward_refs()

class HoldingResponse(BaseModel):
    symbol: str
    quantity: float
    average_cost: float
    current_value: Optional[float] = None
    unrealized_pnl: Optional[float] = None
    
    class Config:
        from_attributes = True


# News schemas
class NewsArticleResponse(BaseModel):
    id: int
    title: str
    content: Optional[str] = None
    url: Optional[str] = None
    source: Optional[str] = None
    published_at: Optional[datetime] = None
    sentiment_score: Optional[float] = None
    sentiment_label: Optional[str] = None
    symbols_mentioned: Optional[List[str]] = None
    
    class Config:
        from_attributes = True

# Backtest schemas
class BacktestCreate(BaseModel):
    strategy_name: str
    start_date: datetime
    end_date: datetime
    initial_capital: float = 10000.0
    strategy_params: Dict[str, Any] = Field(default_factory=dict)

class BacktestResponse(BaseModel):
    id: int
    strategy_name: str
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_value: float
    total_return: float
    sharpe_ratio: Optional[float] = None
    max_drawdown: Optional[float] = None
    win_rate: Optional[float] = None
    total_trades: Optional[int] = None
    created_at: datetime
    
    class Config:
        from_attributes = True
