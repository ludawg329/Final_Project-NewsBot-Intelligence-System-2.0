"""Central configuration for NewsBot 2.0. Real secrets go in environment variables, never in this file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR = (DATA_DIR / d for d in ("raw", "processed", "models", "results"))
RANDOM_STATE = 42
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
HF_TOKEN = os.getenv("HF_TOKEN", "")
