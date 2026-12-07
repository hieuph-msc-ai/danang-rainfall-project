"""Module chứa các thiết lập cấu hình của ứng dụng, bao gồm các biến môi trường và các hằng số cần thiết."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env ở thư mục gốc project
BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is not configured")
