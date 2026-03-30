import sys
import os
from dotenv import load_dotenv
load_dotenv()

# Add backend directory to path so imports work
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from database.database import engine, Base, SessionLocal
from database.models import User
import time

try:
    print("Testing connection to PostgreSQL...")
    engine.connect()
    print("Successfully connected!")
    
    print("Creating tables in Supabase...")
    Base.metadata.create_all(bind=engine)
    print("Tables created effectively.")

    db = SessionLocal()
    
    # Test CRUD operations
    print("Testing CRUD Create...")
    test_user = User(email="test@example.com", username="testuser", hashed_password="hashed_pass")
    db.add(test_user)
    db.commit()
    db.refresh(test_user)
    print(f"User created with ID: {test_user.id}")
    
    print("Testing CRUD Read...")
    retrieved = db.query(User).filter(User.username == "testuser").first()
    print(f"Retrieved User: {retrieved.email}")
    
    print("Testing CRUD Delete...")
    db.delete(retrieved)
    db.commit()
    print("User deleted successfully. CRUD Tests passed!")

except Exception as e:
    print("An error occurred:", str(e))
finally:
    if 'db' in locals():
        db.close()
