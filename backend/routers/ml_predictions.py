from fastapi import APIRouter, Depends, HTTPException, Query
from typing import List, Optional
from database.models import User
from middleware.security import get_current_user
from services.ml_prediction import ml_prediction_service
from services.reinforcement_learning import rl_service
from services.explainable_ai import explainable_ai_service

router = APIRouter(prefix="/api/ml", tags=["machine-learning"])

@router.get("/{symbol}/predict")
async def predict_stock_price(
    symbol: str,
    model_type: str = Query("xgboost", description="Model type (xgboost, random_forest, gradient_boosting)"),
    days_ahead: int = Query(5, le=30, description="Number of days to predict"),
    current_user: User = Depends(get_current_user)
):
    """Get ML predictions for stock price."""
    try:
        # ml_prediction_service.predict is synchronous
        prediction = ml_prediction_service.predict(symbol, model_type, current_user.id)
        return {"symbol": symbol, "prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{symbol}/recommendation")
async def get_trading_recommendation(
    symbol: str,
    current_user: User = Depends(get_current_user)
):
    """Get AI trading recommendation (BUY/SELL/HOLD)."""
    try:
        # Utilizing predict to get the recommendation string
        recommendation = ml_prediction_service.predict(symbol, user_id=current_user.id)
        return {"symbol": symbol, "recommendation": recommendation.get('prediction', 'HOLD')}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{symbol}/explanation")
async def explain_prediction(
    symbol: str,
    model_type: str = Query("xgboost", description="Model type"),
    current_user: User = Depends(get_current_user)
):
    """Get explanation for ML prediction using SHAP/LIME."""
    try:
        explanation = await explainable_ai_service.explain_prediction(symbol, model_type)
        return {"symbol": symbol, "explanation": explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/train")
async def train_model(
    symbols: List[str],
    model_type: str = Query("xgboost", description="Model type to train"),
    current_user: User = Depends(get_current_user)
):
    """Train ML model on specified stocks."""
    try:
        # Using retrain_models for a list of symbols
        ml_prediction_service.retrain_models(symbols, [model_type])
        return {"message": "Model training process completed for given stocks"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/rl/{symbol}/action")
async def get_rl_action(
    symbol: str,
    agent_type: str = Query("ppo", description="RL agent type (ppo, a2c, dqn)"),
    current_user: User = Depends(get_current_user)
):
    """Get reinforcement learning trading action."""
    try:
        action = await rl_service.get_action(symbol, agent_type)
        return {"symbol": symbol, "action": action}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
