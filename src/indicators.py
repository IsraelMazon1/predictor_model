import numpy as np
import pandas as pd

def rsi(series: pd.Series, n: int=14) -> pd.Series:
    d = series.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    rs = up / (down + 1e-12)
    return 100 - (100 / (1 + rs))

def macd(price, fast=12, slow=26, signal=9):
    """
    Robust MACD: accepts a pandas Series (or anything 1D-convertible),
    returns a DataFrame with the same index: ['macd','macdsig','macdhist'].
    """
    if isinstance(price, pd.DataFrame):
        price = price.squeeze("columns")
    price = pd.Series(price).astype(float)
    if price.ndim != 1:
        raise ValueError("macd(): price must be 1D Series-like")

    # Use min_periods=1 so we always get a Series back (with early NaNs)
    ema_fast = price.ewm(span=fast, adjust=False, min_periods=1).mean()
    ema_slow = price.ewm(span=slow, adjust=False, min_periods=1).mean()
    line = ema_fast - ema_slow
    sig  = line.ewm(span=signal, adjust=False, min_periods=1).mean()
    hist = line - sig

    out = pd.concat(
        [line.rename("macd"), sig.rename("macdsig"), hist.rename("macdhist")],
        axis=1,
    )
    return out

