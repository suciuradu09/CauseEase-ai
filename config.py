import os

from sqlalchemy import create_engine


DB_HOST = os.getenv("CAUSEEASE_DB_HOST", "localhost")
DB_PORT = int(os.getenv("CAUSEEASE_DB_PORT", "2486"))
DB_NAME = os.getenv("CAUSEEASE_DB_NAME", "causeease")
DB_USER = os.getenv("CAUSEEASE_DB_USER", "postgres")
DB_PASSWORD = os.getenv("CAUSEEASE_DB_PASSWORD", "admin")

DATABASE_URI = os.getenv(
    "CAUSEEASE_DATABASE_URI",
    f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}",
)

HYBRID_WEIGHTS = {
    "content": float(os.getenv("CAUSEEASE_WEIGHT_CONTENT", "0.45")),
    "collaborative": float(os.getenv("CAUSEEASE_WEIGHT_COLLABORATIVE", "0.35")),
    "location": float(os.getenv("CAUSEEASE_WEIGHT_LOCATION", "0.10")),
    "popularity": float(os.getenv("CAUSEEASE_WEIGHT_POPULARITY", "0.10")),
    "feedback": float(os.getenv("CAUSEEASE_WEIGHT_FEEDBACK", "0.10")),
}

engine = create_engine(DATABASE_URI)
