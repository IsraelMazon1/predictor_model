# src/config.py
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TICKERS = ["BRK-B", "LLY", "ELAN"]
START = "2012-01-01"
END = date.today().isoformat()
INTERVAL = "1d"

HORIZON_DAYS = 5            # <- set to 5 later if you want multi-day
N_SPLITS = 6
MIN_TRAIN_DAYS = 750
EMBARGO_DAYS = 5
DECISION_THRESHOLD = 0.55

DATA_DIR = str(ROOT / "data")
MODELS_DIR = str(ROOT / "models")

# NEW: which quantiles to predict
QUANTILES = [0.1, 0.5, 0.9]
