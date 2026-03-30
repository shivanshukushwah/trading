from sqlalchemy import Column, Integer, String, DateTime, Text, ForeignKey
from sqlalchemy.sql import func
from database.database import Base, SessionLocal
from typing import Optional, Dict, Any
import json
from enum import Enum

class AuditEventType(str, Enum):
    LOGIN = "LOGIN"
    LOGOUT = "LOGOUT"
    REGISTER = "REGISTER"
    PASSWORD_CHANGE = "PASSWORD_CHANGE"
    PROFILE_UPDATE = "PROFILE_UPDATE"
    API_ACCESS = "API_ACCESS"
    FAILED_LOGIN = "FAILED_LOGIN"
    RATE_LIMIT_EXCEEDED = "RATE_LIMIT_EXCEEDED"
    SUSPICIOUS_ACTIVITY = "SUSPICIOUS_ACTIVITY"

class AuditLog(Base):
    """Audit log model for security events."""
    __tablename__ = "audit_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    event_type = Column(String(50), nullable=False)
    ip_address = Column(String(45))  # IPv6 compatible
    user_agent = Column(Text)
    endpoint = Column(String(255))
    method = Column(String(10))
    status_code = Column(Integer)
    details = Column(Text)  # JSON string
    timestamp = Column(DateTime(timezone=True), server_default=func.now())

class AuditService:
    """Service for logging and managing audit events."""
    
    @staticmethod
    def log_event(
        event_type: AuditEventType,
        user_id: Optional[int] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        endpoint: Optional[str] = None,
        method: Optional[str] = None,
        status_code: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        """Log an audit event."""
        db = SessionLocal()
        try:
            audit_log = AuditLog(
                user_id=user_id,
                event_type=event_type.value,
                ip_address=ip_address,
                user_agent=user_agent,
                endpoint=endpoint,
                method=method,
                status_code=status_code,
                details=json.dumps(details) if details else None
            )
            
            db.add(audit_log)
            db.commit()
        finally:
            db.close()
    
    @staticmethod
    def get_user_activity(user_id: int, limit: int = 50):
        """Get recent activity for a user."""
        db = SessionLocal()
        try:
            return db.query(AuditLog).filter(
                AuditLog.user_id == user_id
            ).order_by(AuditLog.timestamp.desc()).limit(limit).all()
        finally:
            db.close()
    
    @staticmethod
    def get_suspicious_activity(hours: int = 24):
        """Get suspicious activity in the last N hours."""
        db = SessionLocal()
        try:
            from datetime import datetime, timedelta
            since = datetime.utcnow() - timedelta(hours=hours)
            
            return db.query(AuditLog).filter(
                AuditLog.timestamp >= since,
                AuditLog.event_type.in_([
                    AuditEventType.FAILED_LOGIN.value,
                    AuditEventType.RATE_LIMIT_EXCEEDED.value,
                    AuditEventType.SUSPICIOUS_ACTIVITY.value
                ])
            ).order_by(AuditLog.timestamp.desc()).all()
        finally:
            db.close()

# Middleware for automatic audit logging
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

class AuditMiddleware(BaseHTTPMiddleware):
    """Middleware to automatically log API requests."""
    
    async def dispatch(self, request: Request, call_next):
        # Extract request info
        ip_address = request.client.host
        user_agent = request.headers.get("user-agent")
        method = request.method
        endpoint = str(request.url.path)
        
        # Process request
        response = await call_next(request)
        
        # Log the request (skip health checks and static files)
        if not endpoint.startswith(("/health", "/static", "/docs", "/openapi.json")):
            AuditService.log_event(
                event_type=AuditEventType.API_ACCESS,
                ip_address=ip_address,
                user_agent=user_agent,
                endpoint=endpoint,
                method=method,
                status_code=response.status_code
            )
        
        return response
