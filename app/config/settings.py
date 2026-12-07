"""Application settings, including environment variables and required constants."""

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    host = os.getenv("HOST")
    username = os.getenv("USERNAME")
    password = os.getenv("PASSWORD")

    if not all([host, username, password]):
        raise ValueError("Missing database environment variables")

    DATABASE_URL = URL.create(
        "postgresql+psycopg",
        username=username,
        password=password,
        host=host,
        port=5432,
        database="neondb",
        query={
            "sslmode": "require",
            "channel_binding": "require",
        },
    )
