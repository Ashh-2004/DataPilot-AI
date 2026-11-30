"""Evidence-grounded Root Cause Analysis for KPI anomalies and period shifts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class RootCauseAnalyzer:
    """Decomposes KPI anomalies across time periods, dimensions, and correlated metrics."""

    @staticmethod
    def analyze(
        df: pd.DataFrame,
        metric_col: str,
        date_col: str | None = None,
        dimension_cols: list[str] | None = None,
        anomaly_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Quantify dimensional contributions and correlated metric movements without claiming causation."""
        if df.empty or metric_col not in df.columns:
            return {"status": "skipped", "reason": f"Metric column '{metric_col}' not available."}

        work = df.copy()
        work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        work = work.dropna(subset=[metric_col])
        if len(work) < 4:
            return {"status": "skipped", "reason": "Insufficient numeric rows for root cause decomposition."}

        # 1. Determine comparison split: chronological periods if date_col exists, else baseline vs anomalous rows
        comparison_mode = "baseline_vs_anomalies"
        baseline_label = "Normal Baseline"
        current_label = "Flagged Anomalies"

        if date_col and date_col in work.columns:
            parsed_dt = pd.to_datetime(work[date_col], errors="coerce", format="mixed")
            valid_dt = work[parsed_dt.notna()].copy()
            if len(valid_dt) >= 4:
                valid_dt["_dt"] = parsed_dt[parsed_dt.notna()]
                valid_dt = valid_dt.sort_values("_dt")
                mid = len(valid_dt) // 2
                base_df = valid_dt.iloc[:mid]
                curr_df = valid_dt.iloc[mid:]
                comparison_mode = "period_over_period"
                baseline_label = f"{base_df['_dt'].min().strftime('%Y-%m-%d')} to {base_df['_dt'].max().strftime('%Y-%m-%d')}"
                current_label = f"{curr_df['_dt'].min().strftime('%Y-%m-%d')} to {curr_df['_dt'].max().strftime('%Y-%m-%d')}"
            else:
                date_col = None

        if comparison_mode == "baseline_vs_anomalies":
            if anomaly_indices:
                anom_set = set(anomaly_indices)
                curr_mask = work.index.isin(anom_set)
                curr_df = work[curr_mask]
                base_df = work[~curr_mask]
                if curr_df.empty or base_df.empty:
                    mid = len(work) // 2
                    base_df = work.iloc[:mid]
                    curr_df = work.iloc[mid:]
            else:
                # Compare top-decile / extreme values against median baseline
                q90 = work[metric_col].quantile(0.90)
                curr_df = work[work[metric_col] >= q90]
                base_df = work[work[metric_col] < q90]
                if curr_df.empty or base_df.empty:
                    mid = len(work) // 2
                    base_df = work.iloc[:mid]
                    curr_df = work.iloc[mid:]

        base_total = float(base_df[metric_col].sum())
        curr_total = float(curr_df[metric_col].sum())
        base_mean = float(base_df[metric_col].mean())
        curr_mean = float(curr_df[metric_col].mean())
        total_delta = curr_total - base_total
        mean_delta = curr_mean - base_mean
        pct_change = (mean_delta / abs(base_mean) * 100.0) if base_mean != 0 else None

        # 2. Decompose changes by available categorical dimensions
        if dimension_cols is None:
            dimension_cols = [
                c for c in work.columns
                if c != metric_col and c != date_col
                and not pd.api.types.is_numeric_dtype(work[c])
                and 1 < work[c].nunique(dropna=True) <= 25
            ][:3]

        dimensional_drivers: list[dict[str, Any]] = []
        for dim in dimension_cols:
            if dim not in work.columns:
                continue
            b_grp = base_df.groupby(dim)[metric_col].sum()
            c_grp = curr_df.groupby(dim)[metric_col].sum()
            all_cats = set(b_grp.index) | set(c_grp.index)
            cat_rows = []
            for cat in all_cats:
                b_val = float(b_grp.get(cat, 0.0))
                c_val = float(c_grp.get(cat, 0.0))
                diff = c_val - b_val
                share = (diff / total_delta * 100.0) if total_delta != 0 else 0.0
                cat_rows.append({
                    "dimension": dim,
                    "category": str(cat),
                    "baseline_total": round(b_val, 2),
                    "current_total": round(c_val, 2),
                    "delta": round(diff, 2),
                    "contribution_pct": round(share, 1),
                })
            cat_rows.sort(key=lambda r: abs(r["delta"]), reverse=True)
            dimensional_drivers.extend(cat_rows[:3])

        dimensional_drivers.sort(key=lambda r: abs(r["delta"]), reverse=True)

        # 3. Investigate related numeric metrics (correlations only; never claim causation)
        related_metrics: list[dict[str, Any]] = []
        num_cols = [
            c for c in work.select_dtypes(include=[np.number]).columns
            if c != metric_col and not str(c).lower().endswith("_id") and str(c).lower() != "id"
        ]
        for other in num_cols:
            corr_val = work[metric_col].corr(work[other])
            if pd.notna(corr_val) and abs(float(corr_val)) >= 0.3:
                related_metrics.append({
                    "metric": other,
                    "pearson_correlation": round(float(corr_val), 3),
                    "relationship": "positive co-movement" if corr_val > 0 else "negative co-movement",
                })
        related_metrics.sort(key=lambda r: abs(r["pearson_correlation"]), reverse=True)

        # 4. Evidence-grounded explanation
        pct_str = f" ({pct_change:+.1f}%)" if pct_change is not None else ""
        explanation_parts = [
            f"Affected metric `{metric_col}` shifted from mean {base_mean:,.2f} ({baseline_label}) "
            f"to {curr_mean:,.2f} ({current_label}){pct_str}."
        ]
        if dimensional_drivers:
            top_d = dimensional_drivers[0]
            explanation_parts.append(
                f"Largest dimensional contributor: `{top_d['dimension']}={top_d['category']}` "
                f"(delta: {top_d['delta']:+,.2f}, {top_d['contribution_pct']:.1f}% of total change)."
            )
        if related_metrics:
            top_r = related_metrics[0]
            explanation_parts.append(
                f"Strongly co-moving metric: `{top_r['metric']}` (r={top_r['pearson_correlation']:+.3f}); "
                "note that correlation reflects co-movement rather than proven causation."
            )

        return {
            "status": "completed",
            "affected_metric": metric_col,
            "comparison_mode": comparison_mode,
            "baseline_period": baseline_label,
            "current_period": current_label,
            "baseline_mean": round(base_mean, 2),
            "current_mean": round(curr_mean, 2),
            "mean_delta": round(mean_delta, 2),
            "pct_change": round(pct_change, 2) if pct_change is not None else None,
            "top_contributors": dimensional_drivers[:5],
            "related_metrics": related_metrics[:5],
            "explanation": " ".join(explanation_parts),
            "limitations": [
                "Dimensional decomposition and Pearson correlations quantify observed associations and contributions, not causal mechanisms.",
            ],
        }
