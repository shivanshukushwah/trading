from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.triggers.cron import CronTrigger
import asyncio
import logging
from typing import List
from services.stock_data import stock_data_service
from services.technical_indicators import technical_indicator_service
from services.pattern_recognition import pattern_recognition_service
from services.alert_system import alert_system
from config.settings import settings

logger = logging.getLogger(__name__)

class DataUpdateScheduler:
    """Scheduler for updating stock data and indicators."""
    
    def __init__(self):
        self.scheduler = AsyncIOScheduler()
        self.popular_stocks = [
            'AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX',
            'AMD', 'INTC', 'CRM', 'ORCL', 'ADBE', 'PYPL', 'UBER', 'SPOT'
        ]
    
    async def update_stock_data(self):
        """Update stock data for popular stocks."""
        try:
            logger.info("Starting stock data update...")
            await stock_data_service.update_stock_list(self.popular_stocks)
            logger.info("Stock data update completed")
        except Exception as e:
            logger.error(f"Error updating stock data: {str(e)}")
    
    async def update_technical_indicators(self):
        """Update technical indicators for all stocks."""
        try:
            logger.info("Starting technical indicators update...")
            
            for symbol in self.popular_stocks:
                # Get recent stock data
                data = stock_data_service.get_stock_data(symbol, days=100)
                if data is not None and not data.empty:
                    # Calculate indicators
                    indicators_df = technical_indicator_service.calculate_all_indicators(data)
                    
                    # Store indicators
                    technical_indicator_service.store_technical_indicators(symbol, indicators_df)
                    
                    # Detect patterns
                    patterns = pattern_recognition_service.detect_patterns(data)
                    pattern_recognition_service.store_patterns(symbol, patterns)
                
                # Small delay to avoid overwhelming the system
                await asyncio.sleep(1)
            
            logger.info("Technical indicators update completed")
            
        except Exception as e:
            logger.error(f"Error updating technical indicators: {str(e)}")
    
    async def market_open_update(self):
        """Special update when market opens."""
        logger.info("Market open - performing comprehensive update")
        await self.update_stock_data()
        await asyncio.sleep(30)  # Wait for data to be stored
        await self.update_technical_indicators()
    
    async def market_close_update(self):
        """Special update when market closes."""
        logger.info("Market close - performing end-of-day update")
        await self.update_stock_data()
        await asyncio.sleep(30)
        await self.update_technical_indicators()
    
    def start(self):
        """Start the scheduler."""
        try:
            # Regular data updates every 5 minutes during market hours
            self.scheduler.add_job(
                self.update_stock_data,
                IntervalTrigger(seconds=settings.DATA_UPDATE_INTERVAL),
                id='stock_data_update',
                replace_existing=True
            )
            
            # Alert system checks every 5 minutes
            self.scheduler.add_job(
                alert_system.run_alert_checks,
                IntervalTrigger(minutes=5),
                id='alert_system_checks',
                replace_existing=True
            )
            
            # Technical indicators update every 15 minutes
            self.scheduler.add_job(
                self.update_technical_indicators,
                IntervalTrigger(minutes=15),
                id='technical_indicators_update',
                replace_existing=True
            )
            
            # Market open update (9:30 AM EST, Monday-Friday)
            self.scheduler.add_job(
                self.market_open_update,
                CronTrigger(hour=9, minute=30, day_of_week='mon-fri'),
                id='market_open_update',
                replace_existing=True
            )
            
            # Market close update (4:00 PM EST, Monday-Friday)
            self.scheduler.add_job(
                self.market_close_update,
                CronTrigger(hour=16, minute=0, day_of_week='mon-fri'),
                id='market_close_update',
                replace_existing=True
            )
            
            self.scheduler.start()
            logger.info("Data update scheduler started")
            
        except Exception as e:
            logger.error(f"Error starting scheduler: {str(e)}")
    
    def stop(self):
        """Stop the scheduler."""
        if self.scheduler.running:
            self.scheduler.shutdown()
            logger.info("Data update scheduler stopped")

# Global scheduler instance
data_scheduler = DataUpdateScheduler()

def start_scheduler():
    """Start the data update scheduler."""
    data_scheduler.start()

def stop_scheduler():
    """Stop the data update scheduler."""
    data_scheduler.stop()
