import asyncio
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Dict, List, Optional, Any
import telegram
from telegram import Bot
import logging
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from database.models import Alert, User, Stock, StockData
from database.database import SessionLocal
from services.stock_data import stock_data_service
from services.news_sentiment import news_sentiment_service
from config.settings import settings
from services.portfolio_management import portfolio_service
from database.models import Portfolio

logger = logging.getLogger(__name__)

class AlertSystem:
    """System for managing and sending alerts."""
    
    def __init__(self):
        self.session = SessionLocal()
        self.telegram_bot = None
        self.email_config = {
            'smtp_server': settings.SMTP_SERVER,
            'smtp_port': settings.SMTP_PORT,
            'username': settings.EMAIL_USERNAME,
            'password': settings.EMAIL_PASSWORD
        }
        
        # Initialize Telegram bot
        if settings.TELEGRAM_BOT_TOKEN:
            try:
                self.telegram_bot = Bot(token=settings.TELEGRAM_BOT_TOKEN)
                logger.info("Telegram bot initialized")
            except Exception as e:
                logger.error(f"Error initializing Telegram bot: {str(e)}")
    
    def __del__(self):
        if hasattr(self, 'session'):
            self.session.close()
    
    def create_alert(self, user_id: int, stock_id: int, alert_type: str, 
                    condition: str, target_value: Optional[float] = None,
                    message: Optional[str] = None, notification_method: str = 'EMAIL') -> Dict[str, Any]:
        """Create a new alert."""
        try:
            alert = Alert(
                user_id=user_id,
                stock_id=stock_id,
                alert_type=alert_type,
                condition=condition,
                target_value=target_value,
                message=message,
                notification_method=notification_method,
                is_active=True
            )
            
            self.session.add(alert)
            self.session.commit()
            self.session.refresh(alert)
            
            logger.info(f"Created alert {alert.id} for user {user_id}")
            
            return {
                'success': True,
                'alert_id': alert.id,
                'alert_type': alert_type,
                'condition': condition,
                'target_value': target_value
            }
            
        except Exception as e:
            logger.error(f"Error creating alert: {str(e)}")
            self.session.rollback()
            return {'success': False, 'error': str(e)}
    
    def get_user_alerts(self, user_id: int, active_only: bool = True) -> List[Dict[str, Any]]:
        """Get all alerts for a user."""
        try:
            query = self.session.query(Alert, Stock).join(
                Stock, Alert.stock_id == Stock.id
            ).filter(Alert.user_id == user_id)
            
            if active_only:
                query = query.filter(Alert.is_active == True)
            
            alerts = query.order_by(Alert.created_at.desc()).all()
            
            alert_data = []
            for alert, stock in alerts:
                alert_data.append({
                    'id': alert.id,
                    'stock_symbol': stock.symbol,
                    'stock_name': stock.name,
                    'alert_type': alert.alert_type,
                    'condition': alert.condition,
                    'target_value': alert.target_value,
                    'message': alert.message,
                    'notification_method': alert.notification_method,
                    'is_active': alert.is_active,
                    'created_at': alert.created_at,
                    'triggered_at': alert.triggered_at
                })
            
            return alert_data
            
        except Exception as e:
            logger.error(f"Error getting user alerts: {str(e)}")
            return []
    
    def update_alert(self, alert_id: int, user_id: int, **kwargs) -> Dict[str, Any]:
        """Update an existing alert."""
        try:
            alert = self.session.query(Alert).filter(
                Alert.id == alert_id,
                Alert.user_id == user_id
            ).first()
            
            if not alert:
                return {'success': False, 'error': 'Alert not found'}
            
            # Update allowed fields
            allowed_fields = ['condition', 'target_value', 'message', 'notification_method', 'is_active']
            for field, value in kwargs.items():
                if field in allowed_fields:
                    setattr(alert, field, value)
            
            self.session.commit()
            
            return {'success': True, 'alert_id': alert_id}
            
        except Exception as e:
            logger.error(f"Error updating alert: {str(e)}")
            self.session.rollback()
            return {'success': False, 'error': str(e)}
    
    def delete_alert(self, alert_id: int, user_id: int) -> Dict[str, Any]:
        """Delete an alert."""
        try:
            alert = self.session.query(Alert).filter(
                Alert.id == alert_id,
                Alert.user_id == user_id
            ).first()
            
            if not alert:
                return {'success': False, 'error': 'Alert not found'}
            
            self.session.delete(alert)
            self.session.commit()
            
            return {'success': True, 'alert_id': alert_id}
            
        except Exception as e:
            logger.error(f"Error deleting alert: {str(e)}")
            self.session.rollback()
            return {'success': False, 'error': str(e)}
    
    async def check_price_alerts(self):
        """Check all price-based alerts."""
        try:
            # Get all active price alerts
            price_alerts = self.session.query(Alert, Stock, User).join(
                Stock, Alert.stock_id == Stock.id
            ).join(
                User, Alert.user_id == User.id
            ).filter(
                Alert.is_active == True,
                Alert.alert_type == 'PRICE'
            ).all()
            
            for alert, stock, user in price_alerts:
                try:
                    # Get current price
                    price_data = await stock_data_service.fetch_real_time_price(stock.symbol)
                    if not price_data:
                        continue
                    
                    current_price = price_data['current_price']
                    target_value = alert.target_value
                    
                    # Check condition
                    triggered = False
                    if alert.condition == '>' and current_price > target_value:
                        triggered = True
                    elif alert.condition == '<' and current_price < target_value:
                        triggered = True
                    elif alert.condition == '>=' and current_price >= target_value:
                        triggered = True
                    elif alert.condition == '<=' and current_price <= target_value:
                        triggered = True
                    elif alert.condition == '=' and abs(current_price - target_value) < 0.01:
                        triggered = True
                    
                    if triggered:
                        # Send notification
                        message = alert.message or f"{stock.symbol} price alert: ${current_price:.2f} {alert.condition} ${target_value:.2f}"
                        
                        await self.send_notification(
                            user, stock.symbol, message, alert.notification_method
                        )
                        
                        # Mark alert as triggered
                        alert.triggered_at = datetime.now()
                        alert.is_active = False  # Deactivate after triggering
                        
                except Exception as e:
                    logger.error(f"Error checking price alert {alert.id}: {str(e)}")
                    continue
            
            self.session.commit()
            
        except Exception as e:
            logger.error(f"Error checking price alerts: {str(e)}")
            self.session.rollback()
    
    async def check_volume_alerts(self):
        """Check volume-based alerts."""
        try:
            volume_alerts = self.session.query(Alert, Stock, User).join(
                Stock, Alert.stock_id == Stock.id
            ).join(
                User, Alert.user_id == User.id
            ).filter(
                Alert.is_active == True,
                Alert.alert_type == 'VOLUME'
            ).all()
            
            for alert, stock, user in volume_alerts:
                try:
                    # Get current volume data
                    price_data = await stock_data_service.fetch_real_time_price(stock.symbol)
                    if not price_data:
                        continue
                    
                    current_volume = price_data.get('volume', 0)
                    target_volume = alert.target_value
                    
                    # Check condition
                    triggered = False
                    if alert.condition == '>' and current_volume > target_volume:
                        triggered = True
                    elif alert.condition == '<' and current_volume < target_volume:
                        triggered = True
                    
                    if triggered:
                        message = alert.message or f"{stock.symbol} volume alert: {current_volume:,} {alert.condition} {target_volume:,}"
                        
                        await self.send_notification(
                            user, stock.symbol, message, alert.notification_method
                        )
                        
                        alert.triggered_at = datetime.now()
                        alert.is_active = False
                        
                except Exception as e:
                    logger.error(f"Error checking volume alert {alert.id}: {str(e)}")
                    continue
            
            self.session.commit()
            
        except Exception as e:
            logger.error(f"Error checking volume alerts: {str(e)}")
            self.session.rollback()
    
    async def check_technical_alerts(self):
        """Check technical indicator-based alerts."""
        try:
            technical_alerts = self.session.query(Alert, Stock, User).join(
                Stock, Alert.stock_id == Stock.id
            ).join(
                User, Alert.user_id == User.id
            ).filter(
                Alert.is_active == True,
                Alert.alert_type == 'TECHNICAL'
            ).all()
            
            for alert, stock, user in technical_alerts:
                try:
                    # Get latest technical indicators
                    from services.technical_indicators import technical_indicator_service
                    indicators = technical_indicator_service.get_latest_indicators(stock.symbol, limit=1)
                    
                    if indicators is None or indicators.empty:
                        continue
                    
                    latest_indicators = indicators.iloc[0]
                    
                    # Check specific technical conditions
                    triggered = False
                    message = ""
                    
                    if 'RSI_OVERSOLD' in alert.condition and latest_indicators.get('rsi', 50) < 30:
                        triggered = True
                        message = f"{stock.symbol} RSI oversold: {latest_indicators.get('rsi', 0):.2f}"
                    elif 'RSI_OVERBOUGHT' in alert.condition and latest_indicators.get('rsi', 50) > 70:
                        triggered = True
                        message = f"{stock.symbol} RSI overbought: {latest_indicators.get('rsi', 0):.2f}"
                    elif 'MACD_BULLISH' in alert.condition:
                        macd = latest_indicators.get('macd', 0)
                        macd_signal = latest_indicators.get('macd_signal', 0)
                        if macd > macd_signal:
                            triggered = True
                            message = f"{stock.symbol} MACD bullish crossover"
                    elif 'MACD_BEARISH' in alert.condition:
                        macd = latest_indicators.get('macd', 0)
                        macd_signal = latest_indicators.get('macd_signal', 0)
                        if macd < macd_signal:
                            triggered = True
                            message = f"{stock.symbol} MACD bearish crossover"
                    
                    if triggered:
                        final_message = alert.message or message
                        
                        await self.send_notification(
                            user, stock.symbol, final_message, alert.notification_method
                        )
                        
                        alert.triggered_at = datetime.now()
                        alert.is_active = False
                        
                except Exception as e:
                    logger.error(f"Error checking technical alert {alert.id}: {str(e)}")
                    continue
            
            self.session.commit()
            
        except Exception as e:
            logger.error(f"Error checking technical alerts: {str(e)}")
            self.session.rollback()
    
    async def check_news_sentiment_alerts(self):
        """Check news sentiment-based alerts."""
        try:
            news_alerts = self.session.query(Alert, Stock, User).join(
                Stock, Alert.stock_id == Stock.id
            ).join(
                User, Alert.user_id == User.id
            ).filter(
                Alert.is_active == True,
                Alert.alert_type == 'NEWS'
            ).all()
            
            for alert, stock, user in news_alerts:
                try:
                    # Get recent news sentiment
                    sentiment_data = news_sentiment_service.get_recent_news_sentiment(stock.symbol, days=1)
                    
                    if sentiment_data.get('total_articles', 0) == 0:
                        continue
                    
                    avg_sentiment = sentiment_data.get('avg_sentiment', 0)
                    
                    # Check sentiment conditions
                    triggered = False
                    message = ""
                    
                    if 'POSITIVE' in alert.condition and avg_sentiment > 0.3:
                        triggered = True
                        message = f"{stock.symbol} positive news sentiment: {avg_sentiment:.2f}"
                    elif 'NEGATIVE' in alert.condition and avg_sentiment < -0.3:
                        triggered = True
                        message = f"{stock.symbol} negative news sentiment: {avg_sentiment:.2f}"
                    elif 'EXTREME_POSITIVE' in alert.condition and avg_sentiment > 0.6:
                        triggered = True
                        message = f"{stock.symbol} extremely positive news sentiment: {avg_sentiment:.2f}"
                    elif 'EXTREME_NEGATIVE' in alert.condition and avg_sentiment < -0.6:
                        triggered = True
                        message = f"{stock.symbol} extremely negative news sentiment: {avg_sentiment:.2f}"
                    
                    if triggered:
                        final_message = alert.message or message
                        
                        await self.send_notification(
                            user, stock.symbol, final_message, alert.notification_method
                        )
                        
                        alert.triggered_at = datetime.now()
                        alert.is_active = False
                        
                except Exception as e:
                    logger.error(f"Error checking news alert {alert.id}: {str(e)}")
                    continue
            
            self.session.commit()
            
        except Exception as e:
            logger.error(f"Error checking news alerts: {str(e)}")
            self.session.rollback()
    
    async def check_loss_prevention_alerts(self):
        """Check for portfolio loss prevention alerts (Stop Loss)."""
        try:
            loss_alerts = self.session.query(Alert, Stock, User).join(
                Stock, Alert.stock_id == Stock.id
            ).join(
                User, Alert.user_id == User.id
            ).filter(
                Alert.is_active == True,
                Alert.alert_type == 'PORTFOLIO_LOSS'
            ).all()

            for alert, stock, user in loss_alerts:
                try:
                    portfolios = self.session.query(Portfolio).filter(Portfolio.user_id == user.id).all()
                    for portfolio in portfolios:
                        holdings = portfolio_service.get_portfolio_holdings(portfolio.id)
                        for holding in holdings:
                            if holding['stock_symbol'] == stock.symbol:
                                pnl_pct = holding.get('unrealized_pnl_pct', 0)
                                target_loss_pct = alert.target_value
                                
                                triggered = False
                                if alert.condition == '<' and pnl_pct < target_loss_pct:
                                    triggered = True
                                elif alert.condition == '<=' and pnl_pct <= target_loss_pct:
                                    triggered = True
                                
                                if triggered:
                                    message = alert.message or f"Loss Prevention Alert! Your holding of {stock.symbol} in portfolio '{portfolio.name}' has dropped by {pnl_pct:.2f}%, passing the {target_loss_pct}% threshold."
                                    await self.send_notification(
                                        user, stock.symbol, message, alert.notification_method
                                    )
                                    alert.triggered_at = datetime.now()
                                    alert.is_active = False # Deactivate after triggering
                except Exception as e:
                    logger.error(f"Error checking loss prevention alert {alert.id}: {str(e)}")
                    continue
            self.session.commit()
        except Exception as e:
            logger.error(f"Error checking loss prevention alerts: {str(e)}")
            self.session.rollback()

    async def send_notification(self, user: User, symbol: str, message: str, method: str):
        """Send notification via specified method."""
        try:
            if method == 'EMAIL' or method == 'BOTH':
                await self.send_email_notification(user.email, symbol, message)
            
            if method == 'TELEGRAM' or method == 'BOTH':
                # Note: In a real implementation, you'd need to store user's Telegram chat ID
                await self.send_telegram_notification(user.id, symbol, message)
                
        except Exception as e:
            logger.error(f"Error sending notification: {str(e)}")
    
    async def send_email_notification(self, email: str, symbol: str, message: str):
        """Send email notification."""
        try:
            if not all([self.email_config['username'], self.email_config['password']]):
                logger.warning("Email configuration not complete")
                return
            
            msg = MIMEMultipart()
            msg['From'] = self.email_config['username']
            msg['To'] = email
            msg['Subject'] = f"Stock Alert: {symbol}"
            
            body = f"""
            Stock Alert Notification
            
            Symbol: {symbol}
            Alert: {message}
            Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            
            This is an automated message from your stock trading system.
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            # Send email
            server = smtplib.SMTP(self.email_config['smtp_server'], self.email_config['smtp_port'])
            server.starttls()
            server.login(self.email_config['username'], self.email_config['password'])
            
            text = msg.as_string()
            server.sendmail(self.email_config['username'], email, text)
            server.quit()
            
            logger.info(f"Email notification sent to {email}")
            
        except Exception as e:
            logger.error(f"Error sending email notification: {str(e)}")
    
    async def send_telegram_notification(self, user_id: int, symbol: str, message: str):
        """Send Telegram notification."""
        try:
            if not self.telegram_bot:
                logger.warning("Telegram bot not configured")
                return
            
            # Note: In a real implementation, you'd need to store and retrieve
            # the user's Telegram chat ID from the database
            chat_id = f"user_{user_id}"  # Placeholder
            
            notification_text = f"🚨 *Stock Alert*\n\n*Symbol:* {symbol}\n*Alert:* {message}\n*Time:* {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            
            await self.telegram_bot.send_message(
                chat_id=chat_id,
                text=notification_text,
                parse_mode='Markdown'
            )
            
            logger.info(f"Telegram notification sent to user {user_id}")
            
        except Exception as e:
            logger.error(f"Error sending Telegram notification: {str(e)}")
    
    async def run_alert_checks(self):
        """Run all alert checks."""
        try:
            logger.info("Running alert checks...")
            
            # Run all alert checks concurrently
            await asyncio.gather(
                self.check_price_alerts(),
                self.check_volume_alerts(),
                self.check_technical_alerts(),
                self.check_news_sentiment_alerts(),
                self.check_loss_prevention_alerts(),
                return_exceptions=True
            )
            
            logger.info("Alert checks completed")
            
        except Exception as e:
            logger.error(f"Error running alert checks: {str(e)}")

# Global instance
alert_system = AlertSystem()
