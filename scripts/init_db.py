"""Init database"""

from sqlalchemy import text
from app.database.connection import Base, engine
from app.database import models as _models  # Register ORM tables on Base.metadata.


def init_database():
    """Initialize the database and create tables."""

    print("Connecting to PostgreSQL...")

    # Test connection
    with engine.connect() as connection:
        result = connection.execute(text("SELECT version()"))

        print("Connected successfully!")
        print(result.scalar())

    # Create tables
    Base.metadata.create_all(bind=engine)

    print("\nDatabase initialization completed!")
    print("Created tables:")

    for table_name in Base.metadata.tables:
        print(f"- {table_name}")


if __name__ == "__main__":
    init_database()
