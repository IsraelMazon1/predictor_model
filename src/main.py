# src/main.py
from datetime import datetime, UTC
from src.config import TICKERS, START, END, INTERVAL, DECISION_THRESHOLD
from src.data import dl_cached
from src.features import make_features
from src.modeling import train_eval_per_ticker

if __name__ == "__main__":
    print(f"Run started {datetime.now(UTC).isoformat()}")

    for t in TICKERS:
        print(f"\n=== {t} ===")
        raw = dl_cached(t, START, END, INTERVAL)
        feat = make_features(raw)
        last_close = float(raw["Adj Close"].iloc[-1])
        train_eval_per_ticker(t, feat, DECISION_THRESHOLD, last_close)
        print(f"Last close: ${last_close:,.2f}")

