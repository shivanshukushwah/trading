import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import xgboost as xgb
import joblib
import os
from datetime import datetime, timedelta
import logging
from sqlalchemy.orm import Session
from database.models import Stock, Prediction, User
from database.database import SessionLocal
from services.technical_indicators import technical_indicator_service
from services.stock_data import stock_data_service
from config.settings import settings
from fastapi import APIRouter

logger = logging.getLogger(__name__)

class MLPredictionService:
    """Service for machine learning-based stock predictions."""
    
    def __init__(self):
        self.session = SessionLocal()
        self.models = {}
        self.scalers = {}
        self.model_path = settings.MODEL_PATH
        os.makedirs(self.model_path, exist_ok=True)
    
    def __del__(self):
        if hasattr(self, 'session'):
            self.session.close()
    
    def prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for ML models."""
        try:
            df = data.copy()
            
            # Technical indicators (already calculated)
            feature_columns = [
                'rsi', 'macd', 'macd_signal', 'macd_histogram',
                'bb_upper', 'bb_middle', 'bb_lower',
                'ema_12', 'ema_26', 'sma_20', 'sma_50',
                'stoch_k', 'stoch_d', 'atr', 'adx', 'williams_r', 'cci'
            ]
            
            # Price-based features
            df['price_change'] = df['close_price'].pct_change()
            df['price_volatility'] = df['price_change'].rolling(window=20).std()
            df['price_momentum_5'] = df['close_price'].pct_change(5)
            df['price_momentum_10'] = df['close_price'].pct_change(10)
            df['price_momentum_20'] = df['close_price'].pct_change(20)
            
            # Volume features
            df['volume_change'] = df['volume'].pct_change()
            df['volume_ma'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_ma']
            
            # Relative position features
            df['price_position_bb'] = (df['close_price'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
            df['price_vs_sma20'] = df['close_price'] / df['sma_20'] - 1
            df['price_vs_sma50'] = df['close_price'] / df['sma_50'] - 1
            
            # Trend features
            df['trend_5'] = np.where(df['close_price'] > df['close_price'].shift(5), 1, 0)
            df['trend_10'] = np.where(df['close_price'] > df['close_price'].shift(10), 1, 0)
            df['trend_20'] = np.where(df['close_price'] > df['close_price'].shift(20), 1, 0)
            
            # Volatility features
            df['high_low_ratio'] = df['high_price'] / df['low_price']
            df['open_close_ratio'] = df['open_price'] / df['close_price']
            
            # Add all new features to feature columns
            additional_features = [
                'price_change', 'price_volatility', 'price_momentum_5', 'price_momentum_10', 'price_momentum_20',
                'volume_change', 'volume_ratio', 'price_position_bb', 'price_vs_sma20', 'price_vs_sma50',
                'trend_5', 'trend_10', 'trend_20', 'high_low_ratio', 'open_close_ratio'
            ]
            
            feature_columns.extend(additional_features)
            
            # Select only available features
            available_features = [col for col in feature_columns if col in df.columns]
            
            return df[available_features].fillna(0)
            
        except Exception as e:
            logger.error(f"Error preparing features: {str(e)}")
            return pd.DataFrame()
    
    def create_target_variable(self, data: pd.DataFrame, horizon: int = 5, threshold: float = 0.02) -> pd.Series:
        """Create target variable for classification (BUY/SELL/HOLD)."""
        try:
            # Calculate future returns
            future_returns = data['close_price'].shift(-horizon) / data['close_price'] - 1
            
            # Create labels based on threshold
            labels = []
            for ret in future_returns:
                if pd.isna(ret):
                    labels.append('HOLD')  # Default for missing values
                elif ret > threshold:
                    labels.append('BUY')
                elif ret < -threshold:
                    labels.append('SELL')
                else:
                    labels.append('HOLD')
            
            return pd.Series(labels, index=data.index)
            
        except Exception as e:
            logger.error(f"Error creating target variable: {str(e)}")
            return pd.Series(['HOLD'] * len(data), index=data.index)
    
    def train_model(self, symbol: str, model_type: str = 'xgboost', test_size: float = 0.2) -> Dict[str, Any]:
        """Train ML model for a specific stock."""
        try:
            # Get stock data with technical indicators
            stock_data = stock_data_service.get_stock_data(symbol, days=1000)  # 3+ years of data
            if stock_data is None or len(stock_data) < 100:
                logger.error(f"Insufficient data for {symbol}")
                return {'success': False, 'error': 'Insufficient data'}
            
            # Calculate technical indicators
            indicators_df = technical_indicator_service.calculate_all_indicators(stock_data)
            
            # Prepare features
            features_df = self.prepare_features(indicators_df)
            if features_df.empty:
                logger.error(f"No features available for {symbol}")
                return {'success': False, 'error': 'No features available'}
            
            # Create target variable
            target = self.create_target_variable(indicators_df)
            
            # Remove rows with missing values
            valid_indices = features_df.dropna().index.intersection(target.dropna().index)
            X = features_df.loc[valid_indices]
            y = target.loc[valid_indices]
            
            if len(X) < 50:
                logger.error(f"Insufficient valid data for {symbol}")
                return {'success': False, 'error': 'Insufficient valid data'}
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model based on type
            if model_type == 'xgboost':
                # Encode labels for XGBoost
                le = LabelEncoder()
                y_train_encoded = le.fit_transform(y_train)
                y_test_encoded = le.transform(y_test)
                
                model = xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42,
                    eval_metric='mlogloss'
                )
                model.fit(X_train_scaled, y_train_encoded)
                
                # Predictions
                y_pred_encoded = model.predict(X_test_scaled)
                y_pred = le.inverse_transform(y_pred_encoded)
                y_pred_proba = model.predict_proba(X_test_scaled)
                
            elif model_type == 'random_forest':
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42
                )
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)
                le = LabelEncoder().fit(y_train)
                
            elif model_type == 'gradient_boosting':
                model = GradientBoostingClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42
                )
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)
                le = LabelEncoder().fit(y_train)
                
            else:  # logistic_regression
                model = LogisticRegression(random_state=42, max_iter=1000)
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)
                le = LabelEncoder().fit(y_train)
            
            # Evaluate model
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            
            # Feature importance
            if hasattr(model, 'feature_importances_'):
                feature_importance = dict(zip(X.columns, model.feature_importances_))
            else:
                feature_importance = {}
            
            # Save model and scaler
            model_filename = f"{symbol}_{model_type}_model.joblib"
            scaler_filename = f"{symbol}_{model_type}_scaler.joblib"
            le_filename = f"{symbol}_{model_type}_label_encoder.joblib"
            
            joblib.dump(model, os.path.join(self.model_path, model_filename))
            joblib.dump(scaler, os.path.join(self.model_path, scaler_filename))
            joblib.dump(le, os.path.join(self.model_path, le_filename))
            
            # Store in memory
            self.models[f"{symbol}_{model_type}"] = {
                'model': model,
                'scaler': scaler,
                'label_encoder': le,
                'feature_columns': list(X.columns),
                'trained_at': datetime.now()
            }
            
            logger.info(f"Model trained for {symbol} with accuracy: {accuracy:.4f}")
            
            return {
                'success': True,
                'accuracy': accuracy,
                'classification_report': report,
                'feature_importance': feature_importance,
                'model_type': model_type,
                'trained_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error training model for {symbol}: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def predict(self, symbol: str, model_type: str = 'xgboost', user_id: Optional[int] = None) -> Dict[str, Any]:
        """Make prediction for a stock."""
        try:
            model_key = f"{symbol}_{model_type}"
            
            # Load model if not in memory
            if model_key not in self.models:
                self.load_model(symbol, model_type)
            
            if model_key not in self.models:
                logger.error(f"Model not found for {symbol}")
                return {'success': False, 'error': 'Model not found'}
            
            model_data = self.models[model_key]
            model = model_data['model']
            scaler = model_data['scaler']
            le = model_data['label_encoder']
            feature_columns = model_data['feature_columns']
            
            # Get latest stock data
            stock_data = stock_data_service.get_stock_data(symbol, days=100)
            if stock_data is None or len(stock_data) < 50:
                return {'success': False, 'error': 'Insufficient recent data'}
            
            # Calculate technical indicators
            indicators_df = technical_indicator_service.calculate_all_indicators(stock_data)
            
            # Prepare features
            features_df = self.prepare_features(indicators_df)
            
            # Get latest features
            latest_features = features_df[feature_columns].iloc[-1:].fillna(0)
            
            # Scale features
            latest_features_scaled = scaler.transform(latest_features)
            
            # Make prediction
            prediction_encoded = model.predict(latest_features_scaled)[0]
            prediction_proba = model.predict_proba(latest_features_scaled)[0]
            
            # Decode prediction
            if hasattr(le, 'inverse_transform'):
                prediction = le.inverse_transform([prediction_encoded])[0]
                classes = le.classes_
            else:
                prediction = prediction_encoded
                classes = model.classes_
            
            # Get confidence (probability of predicted class)
            confidence = max(prediction_proba)
            
            # Create probability dictionary
            proba_dict = dict(zip(classes, prediction_proba))
            
            # Store prediction in database
            if user_id:
                self.store_prediction(
                    user_id=user_id,
                    symbol=symbol,
                    prediction_type=prediction,
                    confidence=confidence,
                    model_used=model_type,
                    features_used=latest_features.to_dict('records')[0]
                )
            
            return {
                'success': True,
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': proba_dict,
                'model_type': model_type,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error making prediction for {symbol}: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def load_model(self, symbol: str, model_type: str):
        """Load model from disk."""
        try:
            model_filename = f"{symbol}_{model_type}_model.joblib"
            scaler_filename = f"{symbol}_{model_type}_scaler.joblib"
            le_filename = f"{symbol}_{model_type}_label_encoder.joblib"
            
            model_path = os.path.join(self.model_path, model_filename)
            scaler_path = os.path.join(self.model_path, scaler_filename)
            le_path = os.path.join(self.model_path, le_filename)
            
            if all(os.path.exists(path) for path in [model_path, scaler_path, le_path]):
                model = joblib.load(model_path)
                scaler = joblib.load(scaler_path)
                le = joblib.load(le_path)
                
                # Get feature columns from a sample prediction
                stock_data = stock_data_service.get_stock_data(symbol, days=50)
                if stock_data is not None:
                    indicators_df = technical_indicator_service.calculate_all_indicators(stock_data)
                    features_df = self.prepare_features(indicators_df)
                    feature_columns = list(features_df.columns)
                else:
                    feature_columns = []
                
                self.models[f"{symbol}_{model_type}"] = {
                    'model': model,
                    'scaler': scaler,
                    'label_encoder': le,
                    'feature_columns': feature_columns,
                    'loaded_at': datetime.now()
                }
                
                logger.info(f"Model loaded for {symbol}_{model_type}")
                
        except Exception as e:
            logger.error(f"Error loading model for {symbol}_{model_type}: {str(e)}")
    
    def store_prediction(self, user_id: int, symbol: str, prediction_type: str, 
                        confidence: float, model_used: str, features_used: Dict):
        """Store prediction in database."""
        try:
            stock = self.session.query(Stock).filter(Stock.symbol == symbol).first()
            if not stock:
                logger.error(f"Stock {symbol} not found")
                return
            
            prediction = Prediction(
                user_id=user_id,
                stock_id=stock.id,
                prediction_type=prediction_type,
                confidence=confidence,
                model_used=model_used,
                features_used=features_used,
                time_horizon='1D'  # Default horizon
            )
            
            self.session.add(prediction)
            self.session.commit()
            
        except Exception as e:
            logger.error(f"Error storing prediction: {str(e)}")
            self.session.rollback()
    
    def batch_predict(self, symbols: List[str], model_type: str = 'xgboost') -> Dict[str, Dict]:
        """Make predictions for multiple stocks."""
        results = {}
        
        for symbol in symbols:
            try:
                result = self.predict(symbol, model_type)
                results[symbol] = result
            except Exception as e:
                logger.error(f"Error predicting {symbol}: {str(e)}")
                results[symbol] = {'success': False, 'error': str(e)}
        
        return results
    
    def retrain_models(self, symbols: List[str], model_types: List[str] = ['xgboost']):
        """Retrain models for multiple stocks."""
        for symbol in symbols:
            for model_type in model_types:
                try:
                    result = self.train_model(symbol, model_type)
                    if result['success']:
                        logger.info(f"Successfully retrained {model_type} for {symbol}")
                    else:
                        logger.error(f"Failed to retrain {model_type} for {symbol}: {result.get('error')}")
                except Exception as e:
                    logger.error(f"Error retraining {model_type} for {symbol}: {str(e)}")

# Global instance
ml_prediction_service = MLPredictionService()
