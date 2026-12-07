"""Module chứa các thiết lập kết nối cơ sở dữ liệu và các tiện ích liên quan."""
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config.settings import DATABASE_URL

# Database engine
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    echo=False
)

# Session factory
session_local = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)

# Base class for ORM models
Base = declarative_base()


def get_db():
    """
    Provide a database session.
    Close the session after usage.
    """
    db = session_local()

    try:
        yield db
    finally:
        db.close()
