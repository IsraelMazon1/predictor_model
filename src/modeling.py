# src/modeling.py
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error

from src.splits import chrono_folds_index
from src.config import (
    N_SPLITS, MIN_TRAIN_DAYS, EMBARGO_DAYS, MODELS_DIR, QUANTILES
)

os.makedirs(MODELS_DIR, exist_ok=True)

# --- helpers ---
def make_clf() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])

def make_reg() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("reg", LinearRegression()),
    ])

def make_qreg(alpha: float) -> GradientBoostingRegressor:
    # Trees don't need scaling
    return GradientBoostingRegressor(
        loss="quantile",
        alpha=alpha,
        n_estimators=500,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.9,
        random_state=42,
    )

def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    # Mean pinball loss
    u = y_true - y_pred
    return float(np.mean(np.maximum(alpha*u, (alpha-1)*u)))

# --- main routine ---
def train_eval_per_ticker(ticker: str, feat: pd.DataFrame, decision_threshold: float, last_close: float) -> None:
    """
    Fits:
      - classifier for p(up)
      - linear regressor for expected log-return
      - quantile regressors at QUANTILES
    Prints OOS metrics and next-day p(up) + price range.
    """
    X = feat.drop(columns=["y_logret_fwd", "y_up_class"])
    y_cls = feat["y_up_class"]
    y_reg = feat["y_logret_fwd"]
    idx = X.index

    p_up_oos = pd.Series(index=idx, dtype=float)
    yhat_ret_oos = pd.Series(index=idx, dtype=float)

    # OOS predictions for quantiles (optional to log)
    q_oos: Dict[float, pd.Series] = {q: pd.Series(index=idx, dtype=float) for q in QUANTILES}

    # Walk-forward
    for i, (tr_idx, te_idx) in enumerate(chrono_folds_index(idx, N_SPLITS, MIN_TRAIN_DAYS, EMBARGO_DAYS)):
        print(f"Fold {i+1}/{N_SPLITS}: training on {len(tr_idx)} samples, testing on {len(te_idx)} samples")

        Xtr, Xte = X.loc[tr_idx], X.loc[te_idx]
        ytr_cls, yte_cls = y_cls.loc[tr_idx], y_cls.loc[te_idx]
        ytr_reg, yte_reg = y_reg.loc[tr_idx], y_reg.loc[te_idx]

        clf = make_clf().fit(Xtr, ytr_cls)
        reg = make_reg().fit(Xtr, ytr_reg)

        p_up_oos.loc[te_idx]   = clf.predict_proba(Xte)[:, 1]
        yhat_ret_oos.loc[te_idx] = reg.predict(Xte)

        # Quantile models per fold
        for q in QUANTILES:
            qreg = make_qreg(q).fit(Xtr, ytr_reg)
            q_oos[q].loc[te_idx] = qreg.predict(Xte)

    # ---- OOS summaries ----
    valid_cls = p_up_oos.dropna()
    valid_reg = yhat_ret_oos.dropna()

    if len(valid_cls) > 0:
        auc = roc_auc_score(y_cls.loc[valid_cls.index], valid_cls.values)
        acc = accuracy_score(y_cls.loc[valid_cls.index], (valid_cls.values > 0.5).astype(int))
        print(f"OOS (clf) AUC {auc:.3f} | Acc@0.5 {acc:.3f}")
    else:
        print("No OOS classifier preds.")

    if len(valid_reg) > 0:
        rmse = float(np.sqrt(mean_squared_error(y_reg.loc[valid_reg.index], valid_reg.values)))
        print(f"OOS (reg) RMSE {rmse:.5f}")
    else:
        print("No OOS regressor preds.")

    # Pinball loss for quantiles (optional metric)
    for q in QUANTILES:
        v = q_oos[q].dropna()
        if len(v) > 0:
            pl = pinball_loss(y_reg.loc[v.index].values, v.values, q)
            print(f"OOS pinball loss q={q:.1f}: {pl:.6f}")

    # ---- Final fit on all data ----
    final_clf = make_clf().fit(X, y_cls)
    final_reg = make_reg().fit(X, y_reg)
    final_qregs = {q: make_qreg(q).fit(X, y_reg) for q in QUANTILES}

    joblib.dump(
        {"clf": final_clf, "reg": final_reg, "qregs": final_qregs, "features": X.columns.tolist(), "quantiles": QUANTILES},
        os.path.join(MODELS_DIR, f"{ticker}_models.joblib")
    )

    # ---- Latest predictions (for "tomorrow") ----
    x_last = X.iloc[[-1]]
    p_up = float(final_clf.predict_proba(x_last)[:, 1][0])
    call = "Higher" if p_up >= decision_threshold else "Lower"
    print(f"p(up) next day: {p_up:.2%} → Call (@{decision_threshold:.2f}): {call}")

    # Point estimate from linear reg (optional)
    yhat_logret = float(final_reg.predict(x_last)[0])
    exp_price = last_close * np.exp(yhat_logret)
    print(f"Expected price (1d): ${exp_price:,.2f} (Δ={np.expm1(yhat_logret):+.2%})")

    # Quantile range (requires QUANTILES=[0.1,0.5,0.9] in config)
    q_preds = {q: float(final_qregs[q].predict(x_last)[0]) for q in QUANTILES}
    q_prices = {q: last_close * np.exp(q_preds[q]) for q in QUANTILES}

    if 0.1 in q_prices and 0.9 in q_prices:
        print(f"Expected range (10–90%): ${q_prices[0.1]:,.2f} → ${q_prices[0.9]:,.2f}")
    if 0.5 in q_prices:
        print(f"Median (50%): ${q_prices[0.5]:,.2f}")


