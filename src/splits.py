import numpy as np
import pandas as pd

def chrono_folds_index(idx: pd.DatetimeIndex, n_splits: int, min_train: int, embargo_days: int=0):
    n = len(idx)
    pts = np.linspace(min_train, n-1, n_splits+1, dtype=int)
    pts[-1] = n
    for i in range(n_splits):
        tr_end, te_end = pts[i], pts[i+1]
        if te_end <= tr_end: continue
        tr_idx, te_idx = idx[:tr_end], idx[tr_end:te_end]
        if embargo_days > 0 and len(te_idx) > 0:
            emb_date = te_idx[-1] + pd.Timedelta(days=embargo_days)
            tr_idx = tr_idx[tr_idx <= emb_date]
        if len(tr_idx) >= min_train and len(te_idx) > 0:
            yield tr_idx, te_idx
