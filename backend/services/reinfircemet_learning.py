import numpy as np
import pandas as pd
import gym
from gym import spaces
from stable_baselines3 import PPO
import joblib
import os
from database.database import SessionLocal
from services.stock_data import stock_data_service
from config.settings import settings

class TradingEnv(gym.Env):
    """Custom Environment for RL trading."""
    metadata = {'render.modes': ['human']}

    def __init__(self, df, initial_balance=10000):
        super(TradingEnv, self).__init__()
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.current_step = 0
        self.balance = initial_balance
        self.shares_held = 0
        self.total_shares_sold = 0
        self.total_sales_value = 0
        self.net_worth = initial_balance
        self.max_steps = len(df) - 1
        # State: [balance, shares_held, close_price, ...features]
        self.action_space = spaces.Discrete(3)  # 0: Hold, 1: Buy, 2: Sell
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(3 + df.shape[1],), dtype=np.float32)

    def reset(self):
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0
        self.total_shares_sold = 0
        self.total_sales_value = 0
        self.net_worth = self.initial_balance
        return self._get_obs()

    def _get_obs(self):
        obs = np.array([
            self.balance,
            self.shares_held,
            self.df.loc[self.current_step, 'close_price'],
        ] + self.df.loc[self.current_step].values.tolist(), dtype=np.float32)
        return obs

    def step(self, action):
        done = self.current_step >= self.max_steps
        price = self.df.loc[self.current_step, 'close_price']
        reward = 0
        # Action: 0=Hold, 1=Buy, 2=Sell
        if action == 1:  # Buy
            shares_bought = self.balance // price
            self.balance -= shares_bought * price
            self.shares_held += shares_bought
        elif action == 2 and self.shares_held > 0:  # Sell
            self.balance += self.shares_held * price
            self.total_shares_sold += self.shares_held
            self.total_sales_value += self.shares_held * price
            self.shares_held = 0
        self.net_worth = self.balance + self.shares_held * price
        reward = self.net_worth - self.initial_balance
        self.current_step += 1
        return self._get_obs(), reward, done, {}

def train_rl_agent(symbol: str, model_path: str = None):
    session = SessionLocal()
    stock_data = stock_data_service.get_stock_data(symbol, days=1000)
    if stock_data is None or len(stock_data) < 100:
        print(f"Insufficient data for {symbol}")
        return
    # Feature engineering (use close_price and technical indicators)
    df = stock_data[['close_price']].copy()
    # Add more features as needed
    env = TradingEnv(df)
    model = PPO('MlpPolicy', env, verbose=1)
    model.learn(total_timesteps=10000)
    # Save best model
    if not model_path:
        model_path = os.path.join(settings.MODEL_PATH, f"{symbol}_ppo_rl_model.zip")
    model.save(model_path)
    print(f"RL model saved to {model_path}")
    session.close()
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import gym
from gym import spaces
from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
import logging
import os
from datetime import datetime
from services.stock_data import stock_data_service
from services.technical_indicators import technical_indicator_service
from config.settings import settings

logger = logging.getLogger(__name__)

class StockTradingEnv(gym.Env):
    """Custom trading environment for reinforcement learning."""
    
    def __init__(self, data: pd.DataFrame, initial_balance: float = 10000, 
                 transaction_cost: float = 0.001, max_position: float = 1.0):
        super(StockTradingEnv, self).__init__()
        
        self.data = data.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.max_position = max_position
        
        # Current state
        self.current_step = 0
        self.balance = initial_balance
        self.position = 0.0  # -1 to 1 (short to long)
        self.total_value = initial_balance
        self.max_value = initial_balance
        
        # Feature columns (technical indicators)
        self.feature_columns = [
            'rsi', 'macd', 'macd_signal', 'bb_upper', 'bb_middle', 'bb_lower',
            'ema_12', 'ema_26', 'sma_20', 'sma_50', 'volume_ratio',
            'price_change', 'price_momentum_5', 'atr'
        ]
        
        # Action space: 0=sell, 1=hold, 2=buy
        self.action_space = spaces.Discrete(3)
        
        # Observation space: technical indicators + position + balance ratio
        n_features = len(self.feature_columns) + 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_features,), dtype=np.float32
        )
        
        # Track performance
        self.trades = []
        self.portfolio_values = []
    
    def reset(self):
        """Reset the environment."""
        self.current_step = 0
        self.balance = self.initial_balance
        self.position = 0.0
        self.total_value = self.initial_balance
        self.max_value = self.initial_balance
        self.trades = []
        self.portfolio_values = []
        
        return self._get_observation()
    
    def _get_observation(self):
        """Get current observation."""
        if self.current_step >= len(self.data):
            return np.zeros(self.observation_space.shape[0])
        
        row = self.data.iloc[self.current_step]
        
        # Technical indicators
        features = []
        for col in self.feature_columns:
            value = row.get(col, 0)
            if pd.isna(value):
                value = 0
            features.append(value)
        
        # Add position and balance ratio
        features.append(self.position)
        features.append(self.balance / self.initial_balance)
        
        return np.array(features, dtype=np.float32)
    
    def step(self, action):
        """Execute one step in the environment."""
        if self.current_step >= len(self.data) - 1:
            return self._get_observation(), 0, True, {}
        
        current_price = self.data.iloc[self.current_step]['close_price']
        next_price = self.data.iloc[self.current_step + 1]['close_price']
        
        # Execute action
        reward = self._execute_action(action, current_price, next_price)
        
        # Move to next step
        self.current_step += 1
        
        # Calculate total portfolio value
        if self.position != 0:
            position_value = self.position * next_price * self.initial_balance
            self.total_value = self.balance + position_value
        else:
            self.total_value = self.balance
        
        # Track maximum value for drawdown calculation
        self.max_value = max(self.max_value, self.total_value)
        self.portfolio_values.append(self.total_value)
        
        # Check if done
        done = self.current_step >= len(self.data) - 1 or self.total_value <= 0
        
        # Additional info
        info = {
            'total_value': self.total_value,
            'position': self.position,
            'balance': self.balance,
            'drawdown': (self.max_value - self.total_value) / self.max_value
        }
        
        return self._get_observation(), reward, done, info
    
    def _execute_action(self, action, current_price, next_price):
        """Execute trading action and calculate reward."""
        old_position = self.position
        
        # Action mapping: 0=sell, 1=hold, 2=buy
        if action == 0:  # Sell
            target_position = -self.max_position
        elif action == 1:  # Hold
            target_position = self.position
        else:  # Buy
            target_position = self.max_position
        
        # Calculate position change
        position_change = target_position - self.position
        
        if abs(position_change) > 0.01:  # Only trade if significant change
            # Calculate transaction cost
            cost = abs(position_change) * current_price * self.initial_balance * self.transaction_cost
            
            # Update balance and position
            self.balance -= cost
            self.balance -= position_change * current_price * self.initial_balance
            self.position = target_position
            
            # Record trade
            self.trades.append({
                'step': self.current_step,
                'action': action,
                'price': current_price,
                'position_change': position_change,
                'cost': cost
            })
        
        # Calculate reward based on position and price change
        price_return = (next_price - current_price) / current_price
        position_return = self.position * price_return
        
        # Reward is the profit/loss from the position
        reward = position_return * self.initial_balance
        
        # Add penalty for excessive trading
        if abs(position_change) > 0.01:
            reward -= abs(position_change) * 10  # Trading penalty
        
        return reward
    
    def get_performance_metrics(self):
        """Calculate performance metrics."""
        if len(self.portfolio_values) < 2:
            return {}
        
        values = np.array(self.portfolio_values)
        returns = np.diff(values) / values[:-1]
        
        total_return = (self.total_value - self.initial_balance) / self.initial_balance
        sharpe_ratio = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0
        max_drawdown = (self.max_value - min(values)) / self.max_value
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': len(self.trades),
            'final_value': self.total_value
        }

class ReinforcementLearningService:
    """Service for reinforcement learning trading agents."""
    
    def __init__(self):
        self.models = {}
        self.model_path = os.path.join(settings.MODEL_PATH, 'rl_models')
        os.makedirs(self.model_path, exist_ok=True)
    
    def prepare_training_data(self, symbol: str, days: int = 1000) -> Optional[pd.DataFrame]:
        """Prepare data for RL training."""
        try:
            # Get stock data
            stock_data = stock_data_service.get_stock_data(symbol, days=days)
            if stock_data is None or len(stock_data) < 200:
                logger.error(f"Insufficient data for {symbol}")
                return None
            
            # Calculate technical indicators
            indicators_df = technical_indicator_service.calculate_all_indicators(stock_data)
            
            # Fill missing values
            indicators_df = indicators_df.fillna(method='forward').fillna(0)
            
            return indicators_df
            
        except Exception as e:
            logger.error(f"Error preparing training data for {symbol}: {str(e)}")
            return None
    
    def train_agent(self, symbol: str, algorithm: str = 'PPO', total_timesteps: int = 100000) -> Dict[str, Any]:
        """Train RL agent for a specific stock."""
        try:
            # Prepare data
            data = self.prepare_training_data(symbol)
            if data is None:
                return {'success': False, 'error': 'Failed to prepare data'}
            
            # Split data for training and validation
            split_idx = int(len(data) * 0.8)
            train_data = data[:split_idx]
            val_data = data[split_idx:]
            
            # Create environments
            train_env = StockTradingEnv(train_data)
            val_env = StockTradingEnv(val_data)
            
            # Initialize agent
            if algorithm == 'PPO':
                model = PPO('MlpPolicy', train_env, verbose=1, tensorboard_log=f"./tensorboard/{symbol}/")
            elif algorithm == 'A2C':
                model = A2C('MlpPolicy', train_env, verbose=1, tensorboard_log=f"./tensorboard/{symbol}/")
            elif algorithm == 'DQN':
                model = DQN('MlpPolicy', train_env, verbose=1, tensorboard_log=f"./tensorboard/{symbol}/")
            else:
                return {'success': False, 'error': f'Unknown algorithm: {algorithm}'}
            
            # Set up evaluation callback
            eval_callback = EvalCallback(
                val_env,
                best_model_save_path=os.path.join(self.model_path, f'{symbol}_{algorithm}_best'),
                log_path=os.path.join(self.model_path, f'{symbol}_{algorithm}_logs'),
                eval_freq=10000,
                deterministic=True,
                render=False
            )
            
            # Train the agent
            logger.info(f"Starting RL training for {symbol} with {algorithm}")
            model.learn(total_timesteps=total_timesteps, callback=eval_callback)
            
            # Save the model
            model_path = os.path.join(self.model_path, f'{symbol}_{algorithm}_final')
            model.save(model_path)
            
            # Evaluate on validation data
            val_env.reset()
            obs = val_env.reset()
            done = False
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = val_env.step(action)
            
            performance = val_env.get_performance_metrics()
            
            # Store model reference
            self.models[f"{symbol}_{algorithm}"] = {
                'model_path': model_path,
                'algorithm': algorithm,
                'trained_at': datetime.now(),
                'performance': performance
            }
            
            logger.info(f"RL training completed for {symbol}. Performance: {performance}")
            
            return {
                'success': True,
                'algorithm': algorithm,
                'performance': performance,
                'model_path': model_path,
                'trained_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error training RL agent for {symbol}: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def predict_action(self, symbol: str, algorithm: str = 'PPO') -> Dict[str, Any]:
        """Get trading action from trained RL agent."""
        try:
            model_key = f"{symbol}_{algorithm}"
            
            # Load model if not in memory
            if model_key not in self.models:
                model_path = os.path.join(self.model_path, f'{symbol}_{algorithm}_final')
                if not os.path.exists(f"{model_path}.zip"):
                    return {'success': False, 'error': 'Model not found'}
                
                if algorithm == 'PPO':
                    model = PPO.load(model_path)
                elif algorithm == 'A2C':
                    model = A2C.load(model_path)
                elif algorithm == 'DQN':
                    model = DQN.load(model_path)
                else:
                    return {'success': False, 'error': f'Unknown algorithm: {algorithm}'}
                
                self.models[model_key] = {
                    'model': model,
                    'algorithm': algorithm,
                    'loaded_at': datetime.now()
                }
            
            model = self.models[model_key]['model']
            
            # Get current market state
            data = self.prepare_training_data(symbol, days=100)
            if data is None or len(data) < 50:
                return {'success': False, 'error': 'Insufficient recent data'}
            
            # Create environment with recent data
            env = StockTradingEnv(data.tail(50))
            obs = env.reset()
            
            # Get action from model
            action, _ = model.predict(obs, deterministic=True)
            
            # Map action to readable format
            action_map = {0: 'SELL', 1: 'HOLD', 2: 'BUY'}
            action_name = action_map.get(action, 'HOLD')
            
            return {
                'success': True,
                'action': action_name,
                'action_code': int(action),
                'algorithm': algorithm,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error getting RL prediction for {symbol}: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def backtest_agent(self, symbol: str, algorithm: str = 'PPO', days: int = 252) -> Dict[str, Any]:
        """Backtest trained RL agent."""
        try:
            model_key = f"{symbol}_{algorithm}"
            
            if model_key not in self.models:
                return {'success': False, 'error': 'Model not found'}
            
            # Get test data
            data = self.prepare_training_data(symbol, days=days + 100)
            if data is None:
                return {'success': False, 'error': 'Failed to get test data'}
            
            # Use last 'days' for backtesting
            test_data = data.tail(days)
            
            # Create environment
            env = StockTradingEnv(test_data)
            model = self.models[model_key]['model']
            
            # Run backtest
            obs = env.reset()
            done = False
            actions_taken = []
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                actions_taken.append(action)
            
            # Get performance metrics
            performance = env.get_performance_metrics()
            
            # Calculate additional metrics
            buy_and_hold_return = (test_data.iloc[-1]['close_price'] - test_data.iloc[0]['close_price']) / test_data.iloc[0]['close_price']
            
            performance['buy_and_hold_return'] = buy_and_hold_return
            performance['excess_return'] = performance['total_return'] - buy_and_hold_return
            performance['actions_distribution'] = {
                'SELL': actions_taken.count(0),
                'HOLD': actions_taken.count(1),
                'BUY': actions_taken.count(2)
            }
            
            return {
                'success': True,
                'performance': performance,
                'backtest_period': days,
                'algorithm': algorithm
            }
            
        except Exception as e:
            logger.error(f"Error backtesting RL agent for {symbol}: {str(e)}")
            return {'success': False, 'error': str(e)}

# Global instance
rl_service = ReinforcementLearningService()
