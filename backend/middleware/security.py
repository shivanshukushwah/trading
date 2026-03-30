from fastapi import Request, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from starlette.middleware.base import BaseHTTPMiddleware
import jwt
from typing import Optional
import time
import redis
from config.settings import settings

# Rate limiting using Redis
redis_client = redis.from_url(settings.REDIS_URL)

class SecurityMiddleware(BaseHTTPMiddleware):
    """Security middleware for rate limiting and request validation."""
    
    async def dispatch(self, request: Request, call_next):
        # Rate limiting
        client_ip = request.client.host
        rate_limit_key = f"rate_limit:{client_ip}"
        
        # Allow 100 requests per minute per IP
        current_requests = redis_client.get(rate_limit_key)
        if current_requests is None:
            redis_client.setex(rate_limit_key, 60, 1)
        else:
            current_requests = int(current_requests)
            if current_requests >= 100:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded"
                )
            redis_client.incr(rate_limit_key)
        
        # Add security headers
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        
        return response

class JWTBearer(HTTPBearer):
    """Custom JWT Bearer authentication."""
    
    def __init__(self, auto_error: bool = True):
        super(JWTBearer, self).__init__(auto_error=auto_error)
    
    async def __call__(self, request: Request):
        credentials: HTTPAuthorizationCredentials = await super(JWTBearer, self).__call__(request)
        if credentials:
            if not credentials.scheme == "Bearer":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Invalid authentication scheme."
                )
            if not self.verify_jwt(credentials.credentials):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Invalid token or expired token."
                )
            return credentials.credentials
        else:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid authorization code."
            )
    
    def verify_jwt(self, jwtoken: str) -> bool:
        """Verify JWT token."""
        try:
            payload = jwt.decode(jwtoken, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
            return True
        except jwt.ExpiredSignatureError:
            return False
        except jwt.InvalidTokenError:
            return False

def verify_api_key(api_key: str) -> bool:
    """Verify API key for external integrations."""
    # In production, store API keys in database with proper hashing
    valid_api_keys = [
        "your-api-key-1",
        "your-api-key-2"
    ]
    return api_key in valid_api_keys

class APIKeyAuth:
    """API Key authentication for external services."""
    
    def __init__(self, api_key_header: str = "X-API-Key"):
        self.api_key_header = api_key_header
    
    async def __call__(self, request: Request):
        api_key = request.headers.get(self.api_key_header)
        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="API Key required"
            )
        
        if not verify_api_key(api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API Key"
            )
        
        return api_key

# Security utilities
def hash_sensitive_data(data: str) -> str:
    """Hash sensitive data like API keys."""
    import hashlib
    return hashlib.sha256(data.encode()).hexdigest()

def generate_api_key() -> str:
    """Generate a new API key."""
    import secrets
    return secrets.token_urlsafe(32)

def validate_password_strength(password: str) -> bool:
    """Validate password strength."""
    if len(password) < 8:
        return False
    
    has_upper = any(c.isupper() for c in password)
    has_lower = any(c.islower() for c in password)
    has_digit = any(c.isdigit() for c in password)
    has_special = any(c in "!@#$%^&*()_+-=[]{}|;:,.<>?" for c in password)
    
    return has_upper and has_lower and has_digit and has_special

def log_security_event(event_type: str, user_id: Optional[int], details: dict):
    """Log security events for monitoring."""
    import logging
    
    security_logger = logging.getLogger("security")
    security_logger.info({
        "event_type": event_type,
        "user_id": user_id,
        "timestamp": time.time(),
        "details": details
    })
