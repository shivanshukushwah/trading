import secrets
import string
from typing import Optional
from datetime import datetime, timedelta
import hashlib
import hmac
from cryptography.fernet import Fernet
from config.settings import settings

class SecurityUtils:
    """Security utility functions."""
    
    @staticmethod
    def generate_secure_token(length: int = 32) -> str:
        """Generate a cryptographically secure random token."""
        alphabet = string.ascii_letters + string.digits
        return ''.join(secrets.choice(alphabet) for _ in range(length))
    
    @staticmethod
    def generate_otp(length: int = 6) -> str:
        """Generate a numeric OTP."""
        return ''.join(secrets.choice(string.digits) for _ in range(length))
    
    @staticmethod
    def hash_data(data: str, salt: Optional[str] = None) -> str:
        """Hash data with optional salt."""
        if salt is None:
            salt = secrets.token_hex(16)
        
        return hashlib.pbkdf2_hex(
            data.encode('utf-8'),
            salt.encode('utf-8'),
            100000,  # iterations
            32  # key length
        )
    
    @staticmethod
    def verify_signature(data: str, signature: str, secret: str) -> bool:
        """Verify HMAC signature."""
        expected_signature = hmac.new(
            secret.encode('utf-8'),
            data.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        
        return hmac.compare_digest(signature, expected_signature)
    
    @staticmethod
    def encrypt_sensitive_data(data: str) -> str:
        """Encrypt sensitive data."""
        key = settings.SECRET_KEY.encode()[:32]  # Use first 32 chars of secret key
        f = Fernet(Fernet.generate_key())  # In production, use a proper key management
        return f.encrypt(data.encode()).decode()
    
    @staticmethod
    def decrypt_sensitive_data(encrypted_data: str) -> str:
        """Decrypt sensitive data."""
        key = settings.SECRET_KEY.encode()[:32]
        f = Fernet(key)
        return f.decrypt(encrypted_data.encode()).decode()
    
    @staticmethod
    def is_safe_url(url: str, allowed_hosts: list) -> bool:
        """Check if URL is safe for redirects."""
        from urllib.parse import urlparse
        
        parsed = urlparse(url)
        return parsed.netloc in allowed_hosts
    
    @staticmethod
    def sanitize_input(input_str: str) -> str:
        """Sanitize user input to prevent XSS."""
        import html
        return html.escape(input_str.strip())
    
    @staticmethod
    def validate_email_format(email: str) -> bool:
        """Validate email format."""
        import re
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return re.match(pattern, email) is not None

class SessionManager:
    """Manage user sessions and tokens."""
    
    def __init__(self):
        self.active_sessions = {}  # In production, use Redis
    
    def create_session(self, user_id: int, token: str, expires_at: datetime):
        """Create a new session."""
        session_id = SecurityUtils.generate_secure_token()
        self.active_sessions[session_id] = {
            'user_id': user_id,
            'token': token,
            'expires_at': expires_at,
            'created_at': datetime.utcnow()
        }
        return session_id
    
    def validate_session(self, session_id: str) -> Optional[dict]:
        """Validate session and return session data."""
        session = self.active_sessions.get(session_id)
        if not session:
            return None
        
        if datetime.utcnow() > session['expires_at']:
            self.revoke_session(session_id)
            return None
        
        return session
    
    def revoke_session(self, session_id: str):
        """Revoke a session."""
        self.active_sessions.pop(session_id, None)
    
    def revoke_all_user_sessions(self, user_id: int):
        """Revoke all sessions for a user."""
        sessions_to_remove = [
            sid for sid, session in self.active_sessions.items()
            if session['user_id'] == user_id
        ]
        
        for session_id in sessions_to_remove:
            self.revoke_session(session_id)

# Global session manager instance
session_manager = SessionManager()
