"""Application settings, including environment variables and required constants."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is not configured")
