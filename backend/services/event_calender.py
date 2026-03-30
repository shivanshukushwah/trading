import requests
import pandas as pd
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import logging
from bs4 import BeautifulSoup
import asyncio
import aiohttp

logger = logging.getLogger(__name__)

class EventCalendarService:
    """Service for tracking economic events and earnings."""
    
    def __init__(self):
        self.earnings_sources = {
            'yahoo_earnings': 'https://finance.yahoo.com/calendar/earnings',
            'investing_earnings': 'https://www.investing.com/earnings-calendar/'
        }
        
        self.economic_sources = {
            'investing_economic': 'https://www.investing.com/economic-calendar/',
            'tradingeconomics': 'https://tradingeconomics.com/calendar'
        }
    
    async def fetch_earnings_calendar(self, days_ahead: int = 7) -> List[Dict[str, Any]]:
        """Fetch upcoming earnings announcements."""
        earnings_events = []
        
        try:
            # Fetch from Yahoo Finance earnings calendar
            yahoo_earnings = await self._fetch_yahoo_earnings(days_ahead)
            earnings_events.extend(yahoo_earnings)
            
            # You could add more sources here
            
        except Exception as e:
            logger.error(f"Error fetching earnings calendar: {str(e)}")
        
        return earnings_events
    
    async def _fetch_yahoo_earnings(self, days_ahead: int) -> List[Dict[str, Any]]:
        """Fetch earnings from Yahoo Finance."""
        earnings = []
        
        try:
            # Calculate date range
            start_date = datetime.now()
            end_date = start_date + timedelta(days=days_ahead)
            
            # Yahoo Finance earnings calendar URL
            url = "https://finance.yahoo.com/calendar/earnings"
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    html = await response.text()
                    soup = BeautifulSoup(html, 'html.parser')
                    
                    # Parse earnings table (this is a simplified example)
                    # In practice, you'd need to handle Yahoo's dynamic content
                    earnings_table = soup.find('table')
                    
                    if earnings_table:
                        rows = earnings_table.find_all('tr')[1:]  # Skip header
                        
                        for row in rows:
                            cells = row.find_all('td')
                            if len(cells) >= 4:
                                earnings.append({
                                    'symbol': cells[0].text.strip(),
                                    'company_name': cells[1].text.strip(),
                                    'earnings_date': cells[2].text.strip(),
                                    'eps_estimate': cells[3].text.strip(),
                                    'event_type': 'EARNINGS',
                                    'source': 'Yahoo Finance'
                                })
                    
        except Exception as e:
            logger.error(f"Error fetching Yahoo earnings: {str(e)}")
        
        return earnings
    
    async def fetch_economic_calendar(self, days_ahead: int = 7) -> List[Dict[str, Any]]:
        """Fetch upcoming economic events."""
        economic_events = []
        
        try:
            # Fetch major economic events
            events = await self._fetch_major_economic_events(days_ahead)
            economic_events.extend(events)
            
        except Exception as e:
            logger.error(f"Error fetching economic calendar: {str(e)}")
        
        return economic_events
    
    async def _fetch_major_economic_events(self, days_ahead: int) -> List[Dict[str, Any]]:
        """Fetch major economic events."""
        events = []
        
        # Predefined major economic events (in practice, you'd fetch from APIs)
        major_events = [
            {
                'event_name': 'Federal Reserve Interest Rate Decision',
                'country': 'US',
                'impact': 'HIGH',
                'frequency': 'Monthly'
            },
            {
                'event_name': 'Non-Farm Payrolls',
                'country': 'US',
                'impact': 'HIGH',
                'frequency': 'Monthly'
            },
            {
                'event_name': 'Consumer Price Index (CPI)',
                'country': 'US',
                'impact': 'HIGH',
                'frequency': 'Monthly'
            },
            {
                'event_name': 'Gross Domestic Product (GDP)',
                'country': 'US',
                'impact': 'HIGH',
                'frequency': 'Quarterly'
            }
        ]
        
        # In a real implementation, you'd fetch actual dates from economic calendar APIs
        for event in major_events:
            events.append({
                'event_name': event['event_name'],
                'country': event['country'],
                'impact': event['impact'],
                'event_date': datetime.now() + timedelta(days=3),  # Placeholder
                'event_type': 'ECONOMIC',
                'source': 'Economic Calendar'
            })
        
        return events
    
    async def get_events_for_symbol(self, symbol: str, days_ahead: int = 30) -> List[Dict[str, Any]]:
        """Get all relevant events for a specific symbol."""
        events = []
        
        try:
            # Get earnings events
            earnings_events = await self.fetch_earnings_calendar(days_ahead)
            symbol_earnings = [e for e in earnings_events if e.get('symbol') == symbol]
            events.extend(symbol_earnings)
            
            # Get economic events (relevant to all stocks)
            economic_events = await self.fetch_economic_calendar(days_ahead)
            events.extend(economic_events)
            
            # Sort by date
            events.sort(key=lambda x: x.get('event_date', datetime.now()))
            
        except Exception as e:
            logger.error(f"Error getting events for {symbol}: {str(e)}")
        
        return events
    
    def create_event_alerts(self, user_id: int, symbol: str, event_types: List[str]) -> List[Dict[str, Any]]:
        """Create alerts for upcoming events."""
        from services.alert_system import alert_system
        
        alerts_created = []
        
        try:
            # Get stock ID
            from database.models import Stock
            from database.database import SessionLocal
            
            session = SessionLocal()
            stock = session.query(Stock).filter(Stock.symbol == symbol).first()
            
            if not stock:
                logger.warning(f"Stock {symbol} not found")
                return alerts_created
            
            # Create alerts for each event type
            for event_type in event_types:
                alert_data = {
                    'user_id': user_id,
                    'stock_id': stock.id,
                    'alert_type': f'EVENT_{event_type}',
                    'condition': f'{event_type} event for {symbol}',
                    'is_active': True
                }
                
                alert_id = alert_system.create_alert(**alert_data)
                if alert_id:
                    alerts_created.append({
                        'alert_id': alert_id,
                        'event_type': event_type,
                        'symbol': symbol
                    })
            
            session.close()
            
        except Exception as e:
            logger.error(f"Error creating event alerts: {str(e)}")
        
        return alerts_created

# Global instance
event_calendar = EventCalendarService()
