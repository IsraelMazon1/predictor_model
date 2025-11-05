# src/data.py
import os
import pandas as pd
import yfinance as yf
from src.config import DATA_DIR

os.makedirs(DATA_DIR, exist_ok=True)

_EXPECTED = ["Date","Open","High","Low","Close","Adj Close","Volume"]

def _download_yf(ticker: str, start: str, end: str, interval: str) -> pd.DataFrame:
    # repair=True helps fix some bad rows; actions False keeps it simple
    df = yf.download(
        ticker, start=start, end=end, interval=interval,
        auto_adjust=False, progress=False, actions=False, repair=True
    )
    if df.empty:
        raise RuntimeError(f"No data downloaded for {ticker}.")

    # Sometimes yfinance returns MultiIndex columns even for 1 ticker
    if isinstance(df.columns, pd.MultiIndex):
        # Take the first level name for each column (e.g., ('Adj Close','BRK-B') -> 'Adj Close')
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    df = df.rename_axis("Date").reset_index()

    # Ensure expected columns exist
    for c in _EXPECTED:
        if c not in df.columns:
            df[c] = pd.NA

    # If Adj Close missing, we’ll fill from Close later
    return df[_EXPECTED].copy()

def _sanitize(df: pd.DataFrame) -> pd.DataFrame:
    # --- shape/columns cleanup ---
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Cache is not a DataFrame")
    if "Date" not in df.columns:
        raise ValueError("Cache missing 'Date' column")

    # Flatten any MultiIndex that survived a CSV round-trip
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join([str(x) for x in tup if str(x) != ""]) for tup in df.columns]

    # Deduplicate columns and keep order
    df = df.loc[:, ~df.columns.duplicated()].copy()
    for c in _EXPECTED:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[_EXPECTED].copy()

    # --- parse dates and index ---
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()

    # --- coerce numerics robustly (strip commas/space, handle 2D) ---
    def _to_num(s):
        # If a 1-col DataFrame slipped in, take the series
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        s = s.astype(str).str.replace(",", "", regex=False).str.strip()
        return pd.to_numeric(s, errors="coerce")

    for c in ["Open","High","Low","Close","Adj Close","Volume"]:
        df[c] = _to_num(df[c])

    # If Adj Close is missing or all NaN, fall back to Close
    if ("Adj Close" not in df.columns) or df["Adj Close"].isna().all():
        if "Close" in df.columns:
            df["Adj Close"] = df["Close"]

    # Pick a price column that actually has values
    price_col = "Adj Close" if df["Adj Close"].notna().any() else "Close"
    df = df.dropna(subset=[price_col])

    # Final subset/order
    out = df[["Open","High","Low","Close","Adj Close","Volume"]]
    if out.empty:
        # As a last resort, try not dropping on any price col (should be rare)
        out = df[["Open","High","Low","Close","Adj Close","Volume"]].copy()
        if out.dropna(how="all").empty:
            raise ValueError("No valid rows after cleaning cache")

    return out

def dl_cached(ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
    cache = os.path.join(DATA_DIR, f"{ticker}_{interval}_{start}_{end}.csv")
    print(f"[cache] {cache}")

    # Try read → sanitize; if anything fails, redownload and overwrite cache
    if os.path.exists(cache):
        try:
            df = pd.read_csv(cache)  # don't parse dates yet; we sanitize below
            return _sanitize(df)
        except Exception as e:
            print(f"[cache] Invalid cache, re-downloading ({e})")

    # Download fresh and save
    fresh = _download_yf(ticker, start, end, interval)
    fresh.to_csv(cache, index=False)
    return _sanitize(fresh)
