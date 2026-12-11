"""Time-series forecasting with chronological train/test evaluation (no data leakage)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


class TimeSeriesForecaster:
    """Forecasts aggregated numeric KPIs over regular time periods with holdout evaluation."""

    @staticmethod
    def forecast(
        df: pd.DataFrame,
        date_col: str,
        value_col: str,
        horizon: int = 6,
        granularity: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate by period, evaluate on a chronological holdout, and forecast future periods."""
        if df.empty or date_col not in df.columns or value_col not in df.columns:
            return {"status": "skipped", "reason": f"Missing required columns '{date_col}' or '{value_col}'."}
        if date_col == value_col:
            return {"status": "skipped", "reason": "date_col and value_col must be distinct columns."}

        horizon = max(1, int(horizon))
        work = df[[date_col, value_col]].copy()
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce", format="mixed")
        work[value_col] = pd.to_numeric(work[value_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        work = work.dropna(subset=[date_col, value_col]).sort_values(date_col)

        if len(work) < 6:
            return {"status": "skipped", "reason": "Insufficient non-null time-series observations (need >= 6)."}

        span_days = (work[date_col].max() - work[date_col].min()).days
        gran = (granularity or "").lower().strip()
        if gran in ("d", "day", "daily"):
            freq, period_code, freq_label = "D", "D", "daily"
        elif gran in ("w", "week", "weekly"):
            freq, period_code, freq_label = "W", "W", "weekly"
        elif gran in ("m", "mo", "month", "monthly"):
            freq, period_code, freq_label = "ME", "M", "monthly"
        elif span_days < 30:
            freq, period_code, freq_label = "D", "D", "daily"
        elif span_days < 90:
            freq, period_code, freq_label = "W", "W", "weekly"
        else:
            freq, period_code, freq_label = "ME", "M", "monthly"

        dt_series = work[date_col].dt.tz_localize(None) if getattr(work[date_col].dt, "tz", None) is not None else work[date_col]
        work["period_dt"] = dt_series.dt.to_period(period_code).dt.to_timestamp()
        series_df = (
            work.groupby("period_dt", as_index=False)[value_col]
            .sum()
            .sort_values("period_dt")
            .reset_index(drop=True)
        )

        if len(series_df) < 6:
            return {
                "status": "skipped",
                "reason": f"Insufficient aggregated periods ({len(series_df)} < 6) for reliable forecasting.",
            }

        # Build strictly deterministic calendar/trend features (no future leakage)
        n = len(series_df)
        series_df["t"] = np.arange(n, dtype=float)
        series_df["month_sin"] = np.sin(2 * np.pi * series_df["period_dt"].dt.month / 12.0)
        series_df["month_cos"] = np.cos(2 * np.pi * series_df["period_dt"].dt.month / 12.0)

        feature_cols = ["t", "month_sin", "month_cos"]
        test_size = max(2, int(round(n * 0.2)))
        if n - test_size < 4:
            test_size = 2
        split_idx = n - test_size

        train_df = series_df.iloc[:split_idx]
        test_df = series_df.iloc[split_idx:]

        eval_model = Ridge(alpha=1.0)
        eval_model.fit(train_df[feature_cols], train_df[value_col])
        test_preds = eval_model.predict(test_df[feature_cols])

        y_true = test_df[value_col].to_numpy(dtype=float)
        mae = float(mean_absolute_error(y_true, test_preds))
        rmse = float(root_mean_squared_error(y_true, test_preds))
        nonzero = y_true != 0
        mape = float(np.mean(np.abs((y_true[nonzero] - test_preds[nonzero]) / y_true[nonzero])) * 100.0) if nonzero.any() else None

        # Baseline comparisons (naive last-value & trailing moving average)
        y_train = train_df[value_col].to_numpy(dtype=float)
        naive_preds = np.full_like(y_true, fill_value=float(y_train[-1]), dtype=float)
        ma_window = min(3, len(y_train))
        ma_preds = np.full_like(y_true, fill_value=float(np.mean(y_train[-ma_window:])), dtype=float)
        naive_mae = float(mean_absolute_error(y_true, naive_preds))
        naive_rmse = float(root_mean_squared_error(y_true, naive_preds))
        ma_mae = float(mean_absolute_error(y_true, ma_preds))
        ma_rmse = float(root_mean_squared_error(y_true, ma_preds))

        # Refit on full series for future horizon
        full_model = Ridge(alpha=1.0)
        full_model.fit(series_df[feature_cols], series_df[value_col])
        in_sample_resid = series_df[value_col].to_numpy(dtype=float) - full_model.predict(series_df[feature_cols])
        resid_std = float(np.std(in_sample_resid, ddof=1)) if len(in_sample_resid) > 1 else 0.0

        last_period = series_df["period_dt"].iloc[-1]
        if freq == "D":
            offset = pd.DateOffset(days=1)
        elif freq == "W":
            offset = pd.DateOffset(weeks=1)
        else:
            offset = pd.DateOffset(months=1)
        future_rows: list[dict[str, Any]] = []
        for step in range(1, horizon + 1):
            fut_dt = last_period + offset * step
            t_val = float(n - 1 + step)
            m_sin = float(np.sin(2 * np.pi * fut_dt.month / 12.0))
            m_cos = float(np.cos(2 * np.pi * fut_dt.month / 12.0))
            pred = float(full_model.predict(pd.DataFrame([{"t": t_val, "month_sin": m_sin, "month_cos": m_cos}]))[0])
            margin = 1.96 * resid_std * np.sqrt(1.0 + step / max(n, 1))
            future_rows.append({
                "period": fut_dt.strftime("%Y-%m-%d"),
                "forecast": round(pred, 2),
                "lower_95": round(pred - margin, 2),
                "upper_95": round(pred + margin, 2),
            })

        return {
            "status": "completed",
            "date_column": date_col,
            "value_column": value_col,
            "frequency": freq_label,
            "historical": [
                {"period": row["period_dt"].strftime("%Y-%m-%d"), "actual": round(float(row[value_col]), 2)}
                for _, row in series_df.iterrows()
            ],
            "forecast": future_rows,
            "model_performance": {
                "model": "RidgeTrendSeasonal",
                "train_periods": int(len(train_df)),
                "test_periods": int(len(test_df)),
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "mape_pct": round(mape, 2) if mape is not None else None,
                "baseline_comparisons": {
                    "naive_last_value": {"mae": round(naive_mae, 2), "rmse": round(naive_rmse, 2)},
                    "moving_average_3": {"mae": round(ma_mae, 2), "rmse": round(ma_rmse, 2)},
                },
            },
            "assumptions": [
                "Assumes additive linear trend and annual seasonality.",
                "Chronological holdout split used to prevent future data leakage.",
            ],
            "limitations": [
                f"Based on {n} aggregated {freq_label} periods; sudden regime shifts are not modeled."
            ],
        }
