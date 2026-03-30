import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import shap
import lime
import lime.tabular
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from sklearn.inspection import permutation_importance
import logging
from services.ml_prediction import ml_prediction_service
from services.stock_data import stock_data_service
from services.technical_indicators import technical_indicator_service

logger = logging.getLogger(__name__)

class ExplainableAIService:
    """Service for explaining ML model predictions."""
    
    def __init__(self):
        self.explainers = {}
    
    def explain_prediction_shap(self, symbol: str, model_type: str = 'xgboost', 
                               num_samples: int = 100) -> Dict[str, Any]:
        """Explain prediction using SHAP values."""
        try:
            model_key = f"{symbol}_{model_type}"
            
            # Get model
            if model_key not in ml_prediction_service.models:
                ml_prediction_service.load_model(symbol, model_type)
            
            if model_key not in ml_prediction_service.models:
                return {'success': False, 'error': 'Model not found'}
            
            model_data = ml_prediction_service.models[model_key]
            model = model_data['model']
            scaler = model_data['scaler']
            feature_columns = model_data['feature_columns']
            
            # Get training data for background
            stock_data = stock_data_service.get_stock_data(symbol, days=500)
            if stock_data is None:
                return {'success': False, 'error': 'No training data available'}
            
            indicators_df = technical_indicator_service.calculate_all_indicators(stock_data)
            features_df = ml_prediction_service.prepare_features(indicators_df)
            
            # Prepare background data
            background_data = features_df[feature_columns].fillna(0).tail(num_samples)
            background_scaled = scaler.transform(background_data)
            
            # Get current data point
            current_data = features_df[feature_columns].fillna(0).tail(1)
            current_scaled = scaler.transform(current_data)
            
            # Create SHAP explainer
            if model_type == 'xgboost':
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(current_scaled)
            else:
                explainer = shap.KernelExplainer(model.predict_proba, background_scaled[:50])
                shap_values = explainer.shap_values(current_scaled)
            
            # Handle multi-class output
            if isinstance(shap_values, list):
                # For multi-class, take the values for the predicted class
                predicted_class = model.predict(current_scaled)[0]
                if hasattr(model, 'classes_'):
                    class_idx = list(model.classes_).index(predicted_class)
                else:
                    class_idx = 0
                shap_values_single = shap_values[class_idx]
            else:
                shap_values_single = shap_values
            
            # Create feature importance dictionary
            feature_importance = {}
            for i, feature in enumerate(feature_columns):
                feature_importance[feature] = float(shap_values_single[0][i])
            
            # Sort by absolute importance
            sorted_importance = dict(sorted(
                feature_importance.items(), 
                key=lambda x: abs(x[1]), 
                reverse=True
            ))
            
            # Generate explanation text
            explanation = self._generate_shap_explanation(sorted_importance, current_data.iloc[0])
            
            return {
                'success': True,
                'method': 'SHAP',
                'feature_importance': sorted_importance,
                'explanation': explanation,
                'model_type': model_type
            }
            
        except Exception as e:
            logger.error(f"Error explaining prediction with SHAP for {symbol}: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def explain_prediction_lime(self, symbol: str, model_type: str = 'xgboost') -> Dict[str, Any]:
        """Explain prediction using LIME."""
        try:
            model_key = f"{symbol}_{model_type}"
            
            # Get model
            if model_key not in ml_prediction_service.models:
                ml_prediction_service.load_model(symbol, model_type)
            
            if model_key not in ml_prediction_service.models:
                return {'success': False, 'error': 'Model not found'}
            
            model_data = ml_prediction_service.models[model_key]
            model = model_data['model']
            scaler = model_data['scaler']
            feature_columns = model_data['feature_columns']
            
            # Get training data
            stock_data = stock_data_service.get_stock_data(symbol, days=500)
            if stock_data is None:
                return {'success': False, 'error': 'No training data available'}
            
            indicators_df = technical_indicator_service.calculate_all_indicators(stock_data)
            features_df = ml_prediction_service.prepare_features(indicators_df)
            
            # Prepare data
            training_data = features_df[feature_columns].fillna(0).tail(200)
            training_scaled = scaler.transform(training_data)
            
            current_data = features_df[feature_columns].fillna(0).tail(1)
            current_scaled = scaler.transform(current_data)
            
            # Create LIME explainer
            explainer = lime.tabular.LimeTabularExplainer(
                training_scaled,
                feature_names=feature_columns,
                class_names=['SELL', 'HOLD', 'BUY'],
                mode='classification'
            )
            
            # Explain instance
            explanation = explainer.explain_instance(
                current_scaled[0],
                model.predict_proba,
                num_features=len(feature_columns)
            )
            
            # Extract feature importance
            feature_importance = {}
            for feature, importance in explanation.as_list():
                # Parse feature name (LIME sometimes modifies them)
                feature_name = feature.split('<=')[0].split('>')[0].strip()
                if feature_name in feature_columns:
                    feature_importance[feature_name] = importance
            
            # Generate explanation text
            explanation_text = self._generate_lime_explanation(feature_importance, current_data.iloc[0])
            
            return {
                'success': True,
                'method': 'LIME',
                'feature_importance': feature_importance,
                'explanation': explanation_text,
                'model_type': model_type
            }
            
        except Exception as e:
            logger.error(f"Error explaining prediction with LIME for {symbol}: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def get_feature_importance(self, symbol: str, model_type: str = 'xgboost') -> Dict[str, Any]:
        """Get global feature importance from the model."""
        try:
            model_key = f"{symbol}_{model_type}"
            
            # Get model
            if model_key not in ml_prediction_service.models:
                ml_prediction_service.load_model(symbol, model_type)
            
            if model_key not in ml_prediction_service.models:
                return {'success': False, 'error': 'Model not found'}
            
            model_data = ml_prediction_service.models[model_key]
            model = model_data['model']
            feature_columns = model_data['feature_columns']
            
            # Get feature importance
            if hasattr(model, 'feature_importances_'):
                importance_values = model.feature_importances_
                feature_importance = dict(zip(feature_columns, importance_values))
            elif hasattr(model, 'coef_'):
                # For linear models, use coefficient magnitudes
                importance_values = np.abs(model.coef_[0])
                feature_importance = dict(zip(feature_columns, importance_values))
            else:
                return {'success': False, 'error': 'Model does not support feature importance'}
            
            # Sort by importance
            sorted_importance = dict(sorted(
                feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            ))
            
            # Generate explanation
            explanation = self._generate_global_importance_explanation(sorted_importance)
            
            return {
                'success': True,
                'method': 'Global Feature Importance',
                'feature_importance': sorted_importance,
                'explanation': explanation,
                'model_type': model_type
            }
            
        except Exception as e:
            logger.error(f"Error getting feature importance for {symbol}: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def explain_prediction_comprehensive(self, symbol: str, model_type: str = 'xgboost') -> Dict[str, Any]:
        """Provide comprehensive explanation using multiple methods."""
        try:
            results = {}
            
            # SHAP explanation
            shap_result = self.explain_prediction_shap(symbol, model_type)
            if shap_result['success']:
                results['shap'] = shap_result
            
            # LIME explanation
            lime_result = self.explain_prediction_lime(symbol, model_type)
            if lime_result['success']:
                results['lime'] = lime_result
            
            # Global feature importance
            importance_result = self.get_feature_importance(symbol, model_type)
            if importance_result['success']:
                results['global_importance'] = importance_result
            
            # Combine explanations
            combined_explanation = self._combine_explanations(results)
            
            return {
                'success': True,
                'symbol': symbol,
                'model_type': model_type,
                'explanations': results,
                'combined_explanation': combined_explanation
            }
            
        except Exception as e:
            logger.error(f"Error providing comprehensive explanation for {symbol}: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def _generate_shap_explanation(self, feature_importance: Dict[str, float], 
                                  current_values: pd.Series) -> str:
        """Generate human-readable explanation from SHAP values."""
        explanation_parts = []
        
        # Get top positive and negative contributors
        positive_features = {k: v for k, v in feature_importance.items() if v > 0}
        negative_features = {k: v for k, v in feature_importance.items() if v < 0}
        
        if positive_features:
            top_positive = list(positive_features.keys())[:3]
            explanation_parts.append(f"Factors supporting a BUY signal: {', '.join(top_positive)}")
        
        if negative_features:
            top_negative = list(negative_features.keys())[:3]
            explanation_parts.append(f"Factors supporting a SELL signal: {', '.join(top_negative)}")
        
        # Add specific values
        for feature, importance in list(feature_importance.items())[:5]:
            current_value = current_values.get(feature, 0)
            direction = "positively" if importance > 0 else "negatively"
            explanation_parts.append(
                f"{feature} (value: {current_value:.3f}) contributes {direction} with impact {abs(importance):.3f}"
            )
        
        return ". ".join(explanation_parts)
    
    def _generate_lime_explanation(self, feature_importance: Dict[str, float], 
                                  current_values: pd.Series) -> str:
        """Generate human-readable explanation from LIME values."""
        explanation_parts = []
        
        sorted_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
        
        for feature, importance in sorted_features[:5]:
            current_value = current_values.get(feature, 0)
            direction = "increases" if importance > 0 else "decreases"
            explanation_parts.append(
                f"{feature} (current: {current_value:.3f}) {direction} prediction confidence by {abs(importance):.3f}"
            )
        
        return ". ".join(explanation_parts)
    
    def _generate_global_importance_explanation(self, feature_importance: Dict[str, float]) -> str:
        """Generate explanation for global feature importance."""
        explanation_parts = []
        
        top_features = list(feature_importance.keys())[:5]
        explanation_parts.append(f"Most important features for this model: {', '.join(top_features)}")
        
        for feature, importance in list(feature_importance.items())[:3]:
            explanation_parts.append(f"{feature} has importance score of {importance:.3f}")
        
        return ". ".join(explanation_parts)
    
    def _combine_explanations(self, results: Dict[str, Dict]) -> str:
        """Combine multiple explanation methods into a coherent summary."""
        explanation_parts = []
        
        if 'shap' in results:
            explanation_parts.append("SHAP Analysis: " + results['shap']['explanation'])
        
        if 'lime' in results:
            explanation_parts.append("LIME Analysis: " + results['lime']['explanation'])
        
        if 'global_importance' in results:
            explanation_parts.append("Model Importance: " + results['global_importance']['explanation'])
        
        return "\n\n".join(explanation_parts)

# Global instance
explainable_ai_service = ExplainableAIService()
