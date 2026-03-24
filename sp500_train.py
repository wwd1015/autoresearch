"""
S&P 500 7-Day Forecast — Training Script
This is the file the agent modifies to improve predictions.

Predicts for each of the next 7 days:
  - Direction (up/down from previous day)
  - % change from day 0 (cumulative)

Usage: uv run sp500_train.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from sp500_prepare import (
    FORECAST_HORIZON, load_all_data, evaluate_forecast, print_results
)

# ---------------------------------------------------------------------------
# Model Configuration (experiment with these!)
# ---------------------------------------------------------------------------

DIRECTION_PARAMS = dict(
    n_estimators=800,
    max_depth=6,
    min_samples_leaf=22,
    max_features="sqrt",
    n_jobs=-1,
)

PCT_PARAMS = dict(
    n_estimators=800,
    max_depth=6,
    min_samples_leaf=22,
    max_features="log2",
    n_jobs=-1,
)

TOP_K_FEATURES = 30

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_and_evaluate():
    # Load data
    X_train, y_train, X_test, y_test, sp500 = load_all_data()

    # Separate direction and pct targets
    dir_cols = [f"direction_day{d}" for d in range(1, FORECAST_HORIZON + 1)]
    pct_cols = [f"pct_day{d}" for d in range(1, FORECAST_HORIZON + 1)]

    y_train_dir = y_train[dir_cols].values
    y_train_pct = y_train[pct_cols].values
    y_test_dir = y_test[dir_cols].values
    y_test_pct = y_test[pct_cols].values

    # Replace inf with NaN, then fill NaN with 0
    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Add targeted interaction features to expand the pool
    for df in [X_train, X_test]:
        # Short-term momentum diverging from long-term (mean-reversion setup)
        df["momentum_divergence"] = df["return_5d"] * (df["return_5d"] - df["return_21d"])
        # Sector rotation signal: tech leadership vs energy
        df["tech_energy_rotation"] = df["xlk_relative"] - df["xle_relative"]
        # Double volatility regime indicator
        df["vix_vol_product"] = df["vix"] * df["volatility_21d"]
        # Risk asset co-movement: BTC and SPY both trending together
        df["btc_sp500_comovement"] = df["btc_return_5d"] * df["return_5d"]
        # Rate fear × vol fear
        df["yield_vix_fear"] = df["yield_curve_5_10"] * df["vix"]
        # Risk-on breadth: small caps leading large caps during rally
        df["smallcap_breadth"] = df["smallcap_vs_sp500"] * df["return_5d"]

    # Exponential sample weights — recent data weighted more
    n_train = len(X_train)
    decay = 0.999
    sample_weights = np.array([decay ** (n_train - 1 - i) for i in range(n_train)])
    sample_weights /= sample_weights.sum() / n_train

    # Feature selection: aggregate importances across all 7 direction days
    print("\nSelecting top features (aggregated across all days)...")
    avg_importances = np.zeros(len(X_train.columns))
    for d in range(FORECAST_HORIZON):
        selector = RandomForestClassifier(
            n_estimators=100, max_depth=6, max_features="log2",
            n_jobs=-1, random_state=42
        )
        selector.fit(X_train, y_train_dir[:, d], sample_weight=sample_weights)
        avg_importances += selector.feature_importances_
    avg_importances /= FORECAST_HORIZON

    top_idx = np.argsort(avg_importances)[::-1][:TOP_K_FEATURES]
    top_features = X_train.columns[top_idx]
    print(f"  Selected {TOP_K_FEATURES} features from {len(X_train.columns)}:")
    for i, feat in enumerate(top_features):
        print(f"    {i+1:2d}. {feat} ({avg_importances[top_idx[i]]:.4f})")

    X_train = X_train[top_features]
    X_test = X_test[top_features]

    # RF is scale-invariant, use raw features
    X_train_scaled = X_train.values
    X_test_scaled = X_test.values

    # Train one model per forecast day for direction
    print("\nTraining direction models...")
    pred_dir = np.zeros_like(y_test_dir)
    for d in range(FORECAST_HORIZON):
        print(f"  Day {d+1}...", end=" ", flush=True)
        model = RandomForestClassifier(**DIRECTION_PARAMS, random_state=42)
        model.fit(X_train_scaled, y_train_dir[:, d], sample_weight=sample_weights)
        pred_dir[:, d] = model.predict(X_test_scaled)
        train_acc = model.score(X_train_scaled, y_train_dir[:, d])
        print(f"train_acc={train_acc:.4f}")

    # Train one model per forecast day for % change
    print("\nTraining % change models...")
    pred_pct = np.zeros_like(y_test_pct)
    for d in range(FORECAST_HORIZON):
        print(f"  Day {d+1}...", end=" ", flush=True)
        model = RandomForestRegressor(**PCT_PARAMS, random_state=42)
        model.fit(X_train_scaled, y_train_pct[:, d], sample_weight=sample_weights)
        # Per-day shrinkage: less for near, more for far
        shrink = 0.4 - 0.04 * d  # 0.40, 0.36, 0.32, 0.28, 0.24, 0.20, 0.16
        pred_pct[:, d] = model.predict(X_test_scaled) * shrink
        train_mae = np.mean(np.abs(model.predict(X_train_scaled) - y_train_pct[:, d]))
        print(f"train_mae={train_mae:.4f}%")

    # Evaluate
    metrics = evaluate_forecast(y_test_dir, pred_dir, y_test_pct, pred_pct)
    print_results(metrics)

    # Show a sample forecast (most recent test date)
    last_idx = X_test.index[-1]
    last_close = sp500.loc[last_idx, "Close"]
    if hasattr(last_close, 'item'):
        last_close = last_close.item()
    print(f"\nSample forecast from {last_idx.date()} (close: ${last_close:,.2f}):")
    for d in range(FORECAST_HORIZON):
        direction = "UP" if pred_dir[-1, d] == 1 else "DOWN"
        arrow = "^" if pred_dir[-1, d] == 1 else "v"
        pct = pred_pct[-1, d]
        price = last_close * (1 + pct / 100)
        print(f"  Day {d+1}: {direction} {arrow}  {pct:+.2f}%  (${price:,.2f})")

    # Overall trend
    up_days = int(np.sum(pred_dir[-1]))
    trend = "Bullish" if up_days >= 4 else "Bearish" if up_days <= 3 else "Neutral"
    total_pct = pred_pct[-1, -1]
    print(f"  => Trend: {trend} ({up_days}/7 up), {total_pct:+.2f}% over 7 days")

if __name__ == "__main__":
    train_and_evaluate()
