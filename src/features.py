import numpy as np
import pandas as pd
from src.indicators import rsi, macd
from src.config import HORIZON_DAYS

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    px = df["Adj Close"]                 # <-- this is a Series
    ret1 = np.log(px).diff()

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    for lb in (5, 10, 20, 60):
        out[f"mom{lb}"]   = px.pct_change(lb)
        out[f"vol{lb}"]   = ret1.rolling(lb).std()
        out[f"vrsurp{lb}"] = (df["Volume"] / df["Volume"].rolling(lb).mean()) - 1

    out["rsi14"] = rsi(px, 14)

    macd_df = macd(px, 12, 26, 9)
    out = out.join(macd_df.reindex(out.index))   # <— explicit index align

    # Targets
    out["y_logret_fwd"] = np.log(px.shift(-HORIZON_DAYS) / px)
    out["y_up_class"]   = (out["y_logret_fwd"] > 0).astype(int)

    return out.dropna()
